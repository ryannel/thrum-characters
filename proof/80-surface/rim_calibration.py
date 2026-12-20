"""Calibrate global poses using only silhouette feasibility on source rays.

Find one 3D point on each source contour ray that best satisfies the
other outlines. Eliminate its unknown depth from a joint least squares
step. Keep camera 0 fixed. No mesh, shape class or vertex enters here.
"""
import cv2
import numpy as np
from dataclasses import dataclass
from scipy.spatial.transform import Rotation
from depth.registration import distance
from depth.camera import Camera
from depth.section import Sensor


def change(base,par,pivot,span):
    """Change one extrinsic frame and its global scale about a common point."""
    if not np.any(par):return base
    rot=Rotation.from_rotvec(par[:3]).as_matrix()@base.R
    old=base.project(pivot)
    desired=old+np.r_[par[4:6]*span*base.scale,0.]
    k=getattr(base,'inverse_distance',0.)
    aspect=getattr(base,'aspect',1.)
    center=getattr(base,'center',base.offset[:2])
    s=base.scale*np.exp(par[3])
    q=rot@pivot
    origin=center+(desired[:2]-center)*(1.-k*q[2])-s*q[:2]*[1.,-aspect]
    offset=np.r_[origin,desired[2]-q[2]]
    if not k and aspect==1.:return Camera(rot,s,offset)
    return Sensor(rot,s,offset,center,k,aspect)


def contour(mask,spacing,holdout):
    """Two interleaved arclength samplings. Only one can drive the fit."""
    chains,_=cv2.findContours(np.uint8(mask),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    result=[]
    for chain in chains:
        x=chain[:,0,:]
        s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
        n=int(s[-1]/spacing)
        if n<2:continue
        u=s[-1]*(np.arange(n)+(.75 if holdout else .25))/n
        result.append(np.column_stack([np.interp(u,s,z) for z in x.T]))
    if not result:raise ValueError('No contour in reference mask')
    return np.vstack(result)


@dataclass
class Screen:
    camera: Camera
    train: np.ndarray
    test: np.ndarray
    ratio: float
    field: np.ndarray

    @classmethod
    def from_mask(cls,c,mask,span,*,pitch=.009,spacing=.049):
        rate=min(1.,1./(span*pitch*c.scale))
        width=spacing*c.scale*span
        grid=cv2.resize(np.float32(mask),None,fx=rate,fy=rate,interpolation=cv2.INTER_AREA)
        d=distance(grid>.5)
        # Interpolate zero halfway between neighbouring in/out samples.
        d=(d-.5*np.sign(d))/(rate*c.scale)
        gy,gx=np.gradient(d*rate)
        field=np.float32(np.stack((d,gx,gy),-1))
        return cls(c,contour(mask,width,False),contour(mask,width,True),rate,field)

    def evaluate(self,xy,gradient=False):
        coeff=self.ratio
        frame=np.float32((xy+.5)*coeff-.5)
        h,w=self.field.shape[:2]
        clipped=np.clip(frame,[0.,0.],[w-1.,h-1.]).astype('f')
        m=cv2.remap(self.field if gradient else self.field[:,:,0],clipped.reshape(-1,1,2)
                    if xy.ndim==2 else clipped,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        if gradient:
            m=m.reshape(*frame.shape[:-1],3)
            return m[...,0],m[...,1:3]
        return m.reshape(frame.shape[:-1])


def samples(uv,z):
    return np.stack((np.broadcast_to(uv[:,0,None],z.shape),
                     np.broadcast_to(uv[:,1,None],z.shape),z),axis=-1)


def resolve(i,uv,cams,screens,span,pivot,scale,*,samples_per_span=14):
    """Find a robust compromise in 1D, including disconnected feasible sets."""
    center=cams[i].project(pivot)[2]
    base=np.full(len(uv),center)
    ray=cams[i].unproject(np.column_stack([uv,base]))
    direction=cams[i].unproject(np.column_stack([uv,base+span]))-ray
    step=1./samples_per_span
    z=np.broadcast_to(np.arange(-3.,3.+step*.5,step),(len(uv),6*samples_per_span+1))
    for k in range(3):
        points=ray[:,None,:]+direction[:,None,:]*z[...,None]
        # An extremely small centre preference resolves an exact tie only.
        loss=1.e-10*z**2
        for j,c in enumerate(cams):
            if i==j:continue
            outside=np.minimum(0.,screens[j].evaluate(c.project(points)[...,:2]))
            loss+=np.log1p((outside/scale)**2)
        best=np.argmin(loss,axis=1)
        offset=z[np.arange(len(uv)),best]
        step*=.2
        z=offset[:,None]+step*np.arange(-5,6)
    return center+span*offset


def blocks(i,uv,cams,screens,span,pivot,scale,derivatives):
    """Block diagonal solve with one scalar nuisance parameter per ray."""
    z=resolve(i,uv,cams,screens,span,pivot,scale)
    xyz=np.column_stack([uv,z])
    point=cams[i].unproject(xyz)
    n=6*len(cams)
    count=len(z)
    a=np.zeros((n,n))
    b=np.zeros(n)
    mixed=np.zeros((count,n))
    diag=np.zeros(count)
    rise=np.zeros(count)
    worst=np.zeros(count)
    if derivatives:
        eps=1.e-5
        plus=np.stack([variants.unproject(xyz) for variants in derivatives[i]]+
                      [cams[i].unproject(xyz+[0.,0.,span*eps])])
    for j,c in enumerate(cams):
        if i==j:continue
        q=c.project(point)[:,:2]
        d,g=screens[j].evaluate(q,gradient=True)
        worst=np.maximum(-d,worst)
        if not derivatives:continue
        valid=np.flatnonzero(d<0.)
        if not len(valid):continue
        u=c.project(plus[:,valid,:])[...,:2]
        w=np.stack([p.project(point[valid])[:,:2] for p in derivatives[j]])
        xy=(np.concatenate((u,w),axis=0)-q[valid])/eps
        slope=np.einsum('rki,ki->kr',xy,g[valid])
        ids=np.r_[6*i:6*i+6,6*j:6*j+6]
        residual=d[valid]
        weight=1./(1.+(residual/scale)**2)
        design=np.delete(slope,6,axis=1)
        ray=slope[:,6]
        a[np.ix_(ids,ids)]+=design.T@(weight[:,None]*design)
        b[ids]+=design.T@(weight*residual)
        diag[valid]+=weight*ray**2
        mixed[np.ix_(valid,ids)]+=design*(ray*weight)[:,None]
        rise[valid]+=ray*weight*residual
    den=np.maximum(.00001*span**2,diag)
    return a-mixed.T@(mixed/den[:,None]),b-mixed.T@(rise/den),worst


def fit(cameras,masks,pivot,span,*,count=7,strength=.085,widths=(.042,.042,.024,.026,.034,.034),
        robust=.086,spacing=.049,pitch=.009,debug=False):
    if (len(masks)!=len(cameras) or len(masks)<2 or min(robust,span,strength,pitch,spacing)<=0 or
            min(widths)<=0 or count<1):raise ValueError('Invalid camera refinement')
    screens=[Screen.from_mask(c,m,span,pitch=pitch,spacing=spacing) for c,m in zip(cameras,masks)]
    par=np.zeros((len(cameras),6))
    def cameras_at():
        return [change(c,p,pivot,span) for c,p in zip(cameras,par)]
    def test(cams):
        return [np.percentile(blocks(i,s.test,cams,screens,span,pivot,span*robust,[])[2],
                              [50,80,95,99]).tolist() for i,s in enumerate(screens)]
    prior=(strength*(.055*span)**2*np.array([len(m.train) for m in screens])[:,None]/
           np.square(widths)).ravel()
    initial=test(cameras)
    for it in range(count):
        cams=cameras_at()
        variations=[[change(c,p+v,pivot,span) for v in np.eye(6)*1.e-5] for c,p in zip(cameras,par)]
        h=np.diag(prior)
        grad=prior*par.ravel()
        scores=[]
        for i,s in enumerate(screens):
            a,b,worst=blocks(i,s.train,cams,screens,span,pivot,span*robust,variations)
            h+=a
            grad+=b
            scores.extend(worst)
        h+=.05*np.diag(np.diag(h))
        shift=np.linalg.solve(h[6:,6:],-grad[6:]).reshape(-1,6)
        par[1:]+=np.clip(.85*shift,-.55*np.array(widths),.55*np.array(widths))
        par=np.clip(par,-2.*np.array(widths),2.*np.array(widths))
        if debug:print("Contour",it,np.round(np.percentile(scores,[50,80,95,99]),3),flush=True)
    revised=cameras_at()
    return revised,dict(changes=par.tolist(),testBefore=initial,testAfter=test(revised))

