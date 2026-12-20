"""Remove unsupported changes in curvature before fine ray integration.

The heat radius is physical. A second difference suppresses short waves
without the large low-frequency contraction of a mean-curvature step.
Measurements protect supported curvature even on a narrow fold.
"""
import numpy as np
from base import unit,ramp
from .surface import normals,average
from .normal_fit import observations,scalar
from .field_axis import field_axis


def iterations(v,t,radius):
    # For nearly isotropic sampling one lazy neighbour step has
    # per-coordinate variance E[edge^2]/4 in the tangent plane.
    step2=np.mean(np.sum((v[t[:,1]]-v[t[:,0]])**2,axis=1))
    return max(1,int(round(4.*radius**2/step2)))


def smooth(matrix,field,number):
    out=field
    for _ in range(number):
        out=.5*(out+matrix@out)
    return out


def remove(v,t,images,span,*,radius=.062,pitch=.007,window=.26,protect=1.,
           high=.76,cap=.034,steps=1):
    if not 0<=protect<=1. or radius<=0. or steps<1:
        raise ValueError('Invalid curvature prior')
    g=average(t,len(v))
    k=iterations(v,t,radius*span)
    n=normals(v,t)
    # Estimate target consistency from unmodified sensors. A neighbouring
    # camera must have actual visibility to protect a crest.
    influence=np.ones(len(v),'f')
    if protect:
        broad=field_axis(v,t,span*window)
        support=np.zeros_like(influence)
        for idx,ids,w,d,dz in observations(v,t,images,broad,n,pitch*span,span,power=5.):
            confidence=w/(w+.075)
            valid=ramp(.72,.987,scalar(n[ids],d))
            support[ids]=np.maximum(support[ids],confidence*valid)
        influence-=protect*smooth(g,support,max(2,k//6))
    result=v
    for _ in range(steps):
        n=normals(result,t)
        avg=smooth(g,result,k)
        shift=scalar(avg-result,n)
        residual=shift-high*smooth(g,shift,k)
        step=influence*cap*span*np.tanh(residual/(cap*span))
        result=result+n*step[:,None]
    return result-v,dict(radiusMm=span*radius,iterations=k,meanStrength=float(influence.mean()))

def excess(predicted,observed,use,sigma):
    """What fraction of local bending is unsupported at this scale?

    Subtract the local mean slope on both sides. A tilt of the reference
    is not a request for smoothing. Do not mix normal codes with the
    background, or penalise an exactly reproduced crease.
    """
    import cv2
    if sigma<=0.:
        raise ValueError('Nonpositive comparison footprint')
    def avg(a):
        return cv2.GaussianBlur(np.float32(a),(0,0),sigma)
    support=avg(use)
    def energy(x):
        mean=avg(x*use[:,:,None])/np.maximum(support,.001)[:,:,None]
        diff=x-mean
        return avg(np.einsum('ijk,ijk->ij',diff,diff)*use)
    ref=energy(observed)
    est=energy(predicted)
    # Weight a local excess and angle mismatch, never a coverage change.
    return np.maximum(0.,(est-ref)/(est+ref+1.e-7))*use


def supported(v,t,images,span,*,radius=.14,pitch=.013,lower=.28,cap=.036,
              coverage=.055,influence=1.6,repeats=1,coherent=False):
    """Relax only the displacement band whose measured normals are quieter."""
    from .match import raster_normals
    from .outline import constraints
    from raster import sample
    import cv2
    if radius<=0. or not 0.<=lower<1. or repeats<1:
        raise ValueError('Invalid curvature band')
    x=np.float32(v)
    g=average(t,len(v))
    k=iterations(v,t,radius*span)
    s=max(1,int(round(k*lower**2)))
    n=normals(x,t)
    guide=unit(smooth(g,n,min(k//4,30)))
    response=np.zeros((len(v),2),'f')
    for e in images:
        c,mask,sdf,z,target,valid,ratio=constraints(e,pitch*span)
        actual,seen,d=raster_normals(c,mask.shape[::-1],x,t,n,exterior_only=True)
        use=seen&mask&(valid>.55)
        strength=excess(actual,target,use,max(.9,.53*radius*span*c.scale))
        q=np.float32(c.project(x))
        h,w=seen.shape
        facing=guide@np.float32(c.R[2])
        ids=np.flatnonzero((q[:,0]>=0)&(q[:,1]>=0)&(q[:,0]<w-1)&(q[:,1]<h-1)&(facing>.03))
        xy=q[ids,:2]
        gap=sample(d,xy,cv2.INTER_NEAREST)-q[ids,2]
        alpha=(e.gain*facing[ids]**4*sample(np.float32(use),xy)*
               ramp(2.4,.65,np.abs(gap)*c.scale))
        response[ids,0]+=alpha*sample(strength,xy)
        response[ids,1]+=alpha
    # Diffuse numerator and denominator separately along the mesh.
    response=smooth(g,response,s)
    weight=np.clip(influence*response[:,0]/(response[:,1]+coverage),0.,1.)
    result=x
    for _ in range(repeats):
        n=normals(result,t)
        if coherent:
            # The proposed displacement describes a band of *broad* shape.
            # Sending adjacent samples along divergent fine-scale normals
            # can fold a smooth carrier underneath its own relief. Match the
            # bandwidth of the motion field to that of the measurement.
            n=unit(smooth(g,n,s))
        a=smooth(g,result,s)
        b=smooth(g,a,max(0,k-s))
        shift=scalar(b-a,n)
        residual=shift-smooth(g,shift,k)
        step=weight*cap*span*np.tanh(residual/(cap*span))
        update=n*step[:,None]
        if coherent:update=smooth(g,update,max(1,s//3))
        result=result+update
    return result-x,dict(radiusMm=span*radius,iterations=k,meanStrength=float(weight.mean()),
                         maxStrength=float(weight.max()))
