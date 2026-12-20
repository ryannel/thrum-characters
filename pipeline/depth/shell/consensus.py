"""Cross-camera support for relief on a single continuous surface.

At a given spatial scale, ask how much of a rendered change in slope can
be predicted by each visible observation. An aligned feature with the right
amplitude has unit support. A second edge with the wrong phase has none.
The filter only acts on the surface, never on a calibrated observation.
"""
import cv2
import numpy as np
from base import unit,ramp
from raster import sample
from .surface import normals,average
from .fairing import smooth,iterations
from .match import raster_normals
from .normal_fit import scalar
from .outline import constraints


def support(actual,target,valid,sigma):
    """Fraction of rendered contrast explained by an unshifted observation."""
    if sigma<=0:
        raise ValueError('The comparison radius must be positive')
    def avg(a):
        return cv2.GaussianBlur(np.float32(a),(0,0),sigma)
    def energy(x,y):
        return avg(np.einsum("ijk,ijk->ij",x,y)*valid)
    area=avg(valid)
    def change(n):
        low=avg(n*valid[...,None])/np.maximum(area,.0001)[...,None]
        return n-low
    a,b=change(actual),change(target)
    aa,bb,ab=energy(a,a),energy(b,b),energy(a,b)
    # The first factor penalizes a wrong direction, the second factor
    # excess amplitude. Sharper evidence is never a reason to flatten.
    denom=np.maximum(np.sqrt(aa*bb),aa)
    return np.clip(ab/np.maximum(denom,1.e-10),0.,1.)*valid


def fit(v,t,images,span,*,radius=.044,pitch=.006,mincos=.33,cap=.016,
        protect=1.5,repeats=1,lower=0.,retain=1.,prior=1.,coherent=False,
        curvature=0.):
    if (radius<=0. or pitch<=0. or cap<=0. or not 0<=mincos<1. or
        repeats<1 or curvature<0. or protect<0 or not 0.<=lower<1 or not 0<=retain<=1 or not 0<=prior<=1):
        raise ValueError('Invalid relief filter')
    x=np.float32(v)
    g=average(t,len(v))
    k=iterations(x,t,span*radius)
    short=int(round(k*lower**2))
    n=normals(x,t)
    guide=unit(smooth(g,n,min(24,k//4)))
    score=np.zeros(len(v),'f')
    visibility=np.zeros_like(score)
    for e in images:
        c,mask,sdf,z,target,valid,ratio=constraints(e,pitch*span)
        actual,seen,d=raster_normals(c,mask.shape[::-1],x,t,n,exterior_only=True)
        use=seen&mask&(valid>.55)
        fraction=support(actual,target,use,max(.9,.6*radius*span*c.scale))
        q=np.float32(c.project(x))
        h,w=seen.shape
        facing=guide@np.float32(c.R[2])
        ids=np.flatnonzero((q[:,0]>=0)&(q[:,1]>=0)&(q[:,0]<w-1)&(q[:,1]<h-1)&(facing>0.))
        xy=q[ids,:2]
        gap=sample(d,xy,cv2.INTER_NEAREST)-q[ids,2]
        alpha=ramp(0.,max(.01,mincos),facing[ids])*ramp(2.5,.70,np.abs(gap)*c.scale)
        visibility[ids]=np.maximum(visibility[ids],alpha*sample(np.float32(use),xy))
        score[ids]=np.maximum(score[ids],alpha*sample(fraction,xy))
    weight=1.-np.minimum(protect*score,1.)
    weight*=prior+(1.-prior)*visibility
    if curvature:
        # RMS normal spread on the connected patch. A weak, poorly
        # correlated wrinkle should not be treated like a sharp return.
        spread=np.maximum(0.,2.-2.*np.linalg.norm(smooth(g,n,k),axis=1))
        weight*=spread/(spread+np.radians(curvature)**2)
    weight=smooth(g,weight,max(1,k//12))
    result=x
    for _ in range(repeats):
        n=normals(result,t)
        if coherent:n=unit(smooth(g,n,short))
        a=smooth(g,result,short)
        b=smooth(g,a,k-short)
        shift=scalar(b-a,n)
        residual=shift-retain*smooth(g,shift,k)
        step=weight*cap*span*np.tanh(residual/(cap*span))
        update=n*step[:,None]
        if coherent:update=smooth(g,update,max(1,short//3))
        result=result+update
    return result-x,dict(radiusMm=span*radius,iterations=k,meanStrength=float(weight.mean()),
                         maxStrength=float(weight.max()),weakSupport=int((score<.5).sum()))

