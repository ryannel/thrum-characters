"""Fit differences in scale and origin between observations of one photograph.

Only a low-dimensional trend is fitted. The prediction still contributes
its own value on each ray. Coefficients reproduce the entire correction.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


def axis_weights(x):
    """Cubic cardinal basis for consecutive control points -1, 0, 1, 2."""
    base = np.floor(x).astype(int)
    t = x-base
    weights = np.stack(((1-t)**3, 4.-6.*t*t+3.*t**3,
                        1.+3.*t+3.*t*t-3.*t**3,t**3),axis=1)/6.
    return base[:,None]+np.arange(4),weights


def design(u,v,width,height):
    i,a = axis_weights(u)
    j,b = axis_weights(v)
    columns = (i[:,None,:]+j[:,:,None]*width).ravel()
    weights = (a[:,None,:]*b[:,:,None]).ravel()
    if (i<0).any() or (i>=width).any() or (j<0).any() or (j>=height).any():
        raise ValueError("Check calibration points against window")
    return sparse.csr_matrix((weights,columns,np.arange(len(u)+1)*16),shape=(len(u),width*height))


def curvature(w,h):
    def axis(n):
        eye = sparse.eye(n,format="csr")
        return eye[2:]-2*eye[1:-1]+eye[:-2],eye[1:]-eye[:-1]
    dxx,dx = axis(w)
    dyy,dy = axis(h)
    rows = sparse.vstack([sparse.kron(sparse.eye(h),dxx),sparse.kron(dyy,sparse.eye(w)),
                          np.sqrt(2)*sparse.kron(dy,dx)],format="csr")
    return (rows.T@rows).tocsc()


@dataclass
class Trend:
    box: tuple
    spacing: float
    controls: np.ndarray

    def read(self,x,y):
        a,b,_,_ = self.box
        u,v = (x+.5-a)/self.spacing+1,(y+.5-b)/self.spacing+1
        def at(t):
            return ndimage.map_coordinates(t,(v,u),order=3,prefilter=False,mode="nearest")
        if self.controls.ndim==2:
            return at(self.controls)
        return np.stack([at(q) for q in self.controls.transpose(2,0,1)],axis=-1)

    def record(self):
        return dict(box=list(self.box),spacing=self.spacing,controls=self.controls.astype(float).round(10).tolist())


def fit(x,y,residual,box,spacing,*,penalty=.08,knee=.002,rounds=5):
    """Robust low-frequency bias in metre or unit-vector coordinates."""
    if (x.shape!=y.shape or x.ndim!=1 or len(x)!=len(residual) or len(x)<32 or
            not np.isfinite(residual).all() or residual.ndim not in (1,2) or
            spacing<=0 or penalty<=0 or knee<=0 or rounds<1):
        raise ValueError("Check residual measurements")
    l,t,r,b = box
    if not (np.all((x>=l-.5)&(x<r-.5)) and np.all((y>=t-.5)&(y<b-.5))):
        raise ValueError("Outside calibration area")
    w = int(np.ceil((r-l)/spacing))+3
    h = int(np.ceil((b-t)/spacing))+3
    a = design((x+.5-l)/spacing,(y+.5-t)/spacing,w,h)
    active = np.maximum(1.,np.count_nonzero(np.asarray(a.sum(axis=0))>.1))
    reg = (len(x)/active)*penalty*(curvature(w,h)+.0001*sparse.eye(h*w,format="csc"))
    values = np.asarray(residual,dtype=float).reshape(len(x),-1)
    weights = np.ones(len(x))
    for _ in range(rounds):
        lhs = a.T@sparse.diags(weights)
        result = spsolve((lhs@a+reg).tocsc(),lhs@values).reshape(h*w,-1)
        error = np.linalg.norm(a@result-values,axis=1)
        weights = 1./np.hypot(1.,error/knee)
    if not np.isfinite(result).all():
        raise ValueError("Cannot fit window offsets")
    return Trend(tuple(box),float(spacing),result.reshape((h,w)+residual.shape[1:]).astype("f"))


def line(a,b,*,knee=.004):
    """Positive-away predictor to signed relief. Fit using float64 throughout."""
    x,y = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if (x.shape!=y.shape or x.ndim!=1 or len(x)<32 or not np.isfinite(x+y).all()
            or np.ptp(x)<1.e-9 or knee<=0):
        raise ValueError("Need distinct paired ranges")
    w = np.ones_like(x)
    for _ in range(7):
        dx = x-np.average(x,weights=w)
        slope = (dx*w)@y/((dx*w)@dx)
        origin = np.average(y-slope*x,weights=w)
        w = 1./np.hypot(1.,(slope*x+origin-y)/knee)
    if not np.isfinite(slope+origin) or slope>=0:
        raise ValueError("Check range direction")
    return float(slope),float(origin)
