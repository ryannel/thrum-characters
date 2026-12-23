"""Cross-register overlapping predictions in a single photograph.

Coordinates are half-open photo rectangles. A prediction at index i samples
the centre (i + 1/2) of a cell. Heights and orientations are never derived
from each other. The reference mask defines the only output rays.
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)


def angles(a,b):
    if a.shape!=b.shape or a.shape[-1]!=3 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Check measured directions")
    return np.degrees(2*np.arcsin(np.minimum(1.,np.linalg.norm(unit(a)-unit(b),axis=-1)*.5)))


def smoothstep(t):
    x = np.clip(t,0.,1.)
    return x*x*(3.-2.*x)


def close_support(mask):
    return ndimage.distance_transform_edt(~mask,return_distances=False,return_indices=True)


def corrected_coordinates(x,y,box,shape):
    x0,y0,x1,y1 = box
    h,w = shape
    return (x+.5-x0)*(w/(x1-x0))-.5,(y+.5-y0)*(h/(y1-y0))-.5


def centre_mask(mask,box,shape):
    x,y,a,b = box
    h,w = shape
    if mask.dtype!=bool or mask.ndim!=2 or not (0<=x<a<=mask.shape[1] and 0<=y<b<=mask.shape[0]):
        raise ValueError("Window must lie inside the full photograph")
    u = np.floor(x+(np.arange(w)+.5)*(a-x)/w).astype(int)
    v = np.floor(y+(np.arange(h)+.5)*(b-y)/h).astype(int)
    return mask[np.ix_(v,u)]


def rotation(a,b):
    """Robust proper rotation from b to a. Estimate no spatial displacement."""
    if a.ndim!=2 or a.shape[1]!=3 or b.shape!=a.shape or len(a)<20:
        raise ValueError("Need common direction measurements")
    a,b = unit(a.astype(float)),unit(b.astype(float))
    if (not (np.isfinite(a).all() and np.isfinite(b).all()) or
            min(np.linalg.matrix_rank(a),np.linalg.matrix_rank(b))<2):
        raise ValueError("Insufficient independent directions")
    weights = np.ones(len(a))
    for _ in range(6):
        u,_,v = np.linalg.svd(a.T@(weights[:,None]*b))
        u[:,-1] *= np.linalg.det(u@v)
        r = u@v
        error = np.linalg.norm(a-b@r.T,axis=1)
        knee = max(.01,1.5*np.median(error))
        weights = 1./(1.+(error/knee)**2)
    return r


def unshift(values,steps):
    """Undo an integer input translation. Zero votes for copied padding."""
    if values.ndim not in (3,4) or len(steps)!=len(values) or not np.isfinite(values).all():
        raise ValueError("Supply the raw measurements and origins")
    h,w = values.shape[1:3]
    total = np.zeros(values.shape[1:],dtype=float)
    votes = np.zeros((h,w),np.int32)
    for (dx,dy),v in zip(steps,values,strict=True):
        if not (isinstance(dx,int) and isinstance(dy,int) and abs(dx)<w and abs(dy)<h):
            raise ValueError("Invalid prediction offset")
        y,x = max(-dy,0),max(-dx,0)
        b,a = min(h,h-dy),min(w,w-dx)
        total[y:b,x:a] += v[y+dy:b+dy,x+dx:a+dx]
        votes[y:b,x:a] += 1
    norm = np.maximum(1,votes)
    return (total/(norm if values.ndim==3 else norm[...,None])).astype("f"),votes


@dataclass
class Field:
    name: str
    box: tuple
    values: np.ndarray
    support: np.ndarray

    def __post_init__(self):
        if (self.values.ndim not in (2,3) or self.values.shape[:2]!=self.support.shape or
                self.support.dtype!=bool or not np.any(self.support) or
                not np.isfinite(self.values[self.support]).all()):
            raise ValueError("Check field support and dimensions")
        self.mass = self.support.astype("f")
        self._indices = None
        self._components = [np.where(self.support,a,0.).astype("f") for a in
                            (self.values.transpose(2,0,1) if self.values.ndim==3 else [self.values])]

    def read(self,x,y):
        """Bilinear interpolation renormalised on just the in-mask samples.

        Return footprint mass before renormalisation. A zero needs an explicit
        origin flag even when the colour outline is unambiguous.
        """
        u,v = corrected_coordinates(x,y,self.box,self.support.shape)
        def sample(a):
            return ndimage.map_coordinates(a,[v,u],order=1,mode="nearest")
        mass = sample(self.mass)
        vec = self.values.ndim==3
        def component(a):
            return sample(a)/np.maximum(1.e-9,mass)
        result = (np.stack([component(a) for a in self._components],axis=-1)
                  if vec else component(self._components[0]))
        empty = mass<1.e-6
        if empty.any():
            if self._indices is None:
                self._indices = close_support(self.support)
            i = np.clip(np.rint(v[empty]).astype(int),0,self.mass.shape[0]-1)
            j = np.clip(np.rint(u[empty]).astype(int),0,self.mass.shape[1]-1)
            result[empty] = self.values[tuple(self._indices[:,i,j])]
        return (unit(result) if vec else result),mass
