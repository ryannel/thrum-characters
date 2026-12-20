"""Fair high curvature without borrowing an edge from a different layer.

Protect an actual surface if it is seen broadside and has the measured
orientation on that ray. An isolated ridge with large angular errors in
all cameras is regularized along its own mesh neighbours. Never move an
image or infer evidence across a hidden boundary.
"""
import numpy as np
import cv2
from base import unit,ramp
from raster import sample
from ..section import raster_camera
from .surface import average,normals
from .fairing import smooth,iterations
from .normal_fit import scalar
from .outline import constraints


def confidence(v,t,images,n,guide,span,*,pitch,angle,relief):
    score=np.zeros(len(v),'f')
    for e in images:
        c,m,sdf,z,target,valid,ratio=constraints(e,pitch*span)
        q=np.float32(c.project(v))
        h,w=m.shape
        facing=guide@np.float32(c.R[2])
        ids=np.flatnonzero((q[:,0]>=0)&(q[:,1]>=0)&(q[:,0]<w-1)&(q[:,1]<h-1)&(facing>.03))
        xy=q[ids,:2]
        hit,_,d=raster_camera(c,q,t,w,h,exterior_only=True)
        surface=sample(d,xy,cv2.INTER_NEAREST)
        shown=ramp(2.2,.7,np.abs(surface-q[ids,2])*c.scale)
        reliable=sample(valid*np.float32(m),xy)
        align=unit(sample(target,xy))
        match=scalar(n[ids],align@np.float32(c.R))
        dz=np.abs(q[ids,2]-sample(z,xy,cv2.INTER_NEAREST))
        # Smooth functions of physical depth and angular discrepancy.
        # A grazing or poorly resolved ray cannot corroborate a fold.
        agree=ramp(np.cos(np.radians(angle)),np.cos(np.radians(.4*angle)),match)
        across=ramp(.06,.68,np.minimum(facing[ids],align[:,2]*1.3))
        depth=1./(1.+(dz/(span*relief))**2)
        proposed=agree*across*shown*depth*ramp(.45,.83,reliable)
        score[ids]=np.maximum(score[ids],proposed)
    return score


def ambiguous(v,t,images,span,*,pitch,jump,reach):
    """Where the first hit can change layers under a small camera movement.

    A long-range discontinuity in at least one observation is necessary.
    Restrict influence to a narrow tube around that measured depth interval,
    including an occluded surface only if it lies *between* those layers.
    This is a geometric prior only. Never change which pixels are scored.
    """
    from scipy.spatial import cKDTree
    from .occluding import edges
    if min(jump,reach)<=0:
        raise ValueError('Invalid layer distance')
    near=np.zeros(len(v),'f')
    for e in images:
        c,m,sdf,z,target,valid,ratio=constraints(e,pitch*span)
        layer=edges(z,(valid>.62)&m,c.scale,max(jump*span,5./c.scale))
        if not len(layer.xy):
            continue
        q=np.float32(c.project(v))
        px=c.scale*span
        d,j=cKDTree(layer.xy).query(q[:,:2],distance_upper_bound=reach*px)
        ids=np.flatnonzero(j<len(layer.xy))
        k=j[ids]
        foreground=layer.near[k]
        background=foreground-layer.jump[k]
        depth=q[ids,2]
        slack=np.maximum(np.maximum(0.,background-depth),depth-foreground)
        distance=np.hypot(d[ids]/px,slack/span)
        w=ramp(reach,reach*.4,distance)*ramp(jump,jump*2.,layer.jump[k]/span)
        near[ids]=np.maximum(near[ids],w)
    return near


def fit(v,t,images,span,*,pitch=.0058,radius=.042,angle=28.,relief=.14,
        start=7.,full=31.,retention=.31,stiffness=1.5,relax=.57,guard=.0,layers=None):
    """A local diffusion whose timestep vanishes at supported samples."""
    if (min(pitch,radius,angle,relief,span)<=0. or not 0<=start<full or
        not 0<=retention<=1. or not 0<relax<=1. or stiffness<0. or not 0<=guard<=1.):
        raise ValueError('Invalid surface regularization parameters')
    x=np.float32(v)
    g=average(t,len(v))
    k=iterations(x,t,radius*span)
    n=normals(x,t)
    mean=smooth(g,n,k)
    guide=unit(mean)
    # Angular RMS spread of unit normals, with the area sampled along
    # the surface. Adjacent air-separated sheets never contribute.
    sigma=np.degrees(np.sqrt(np.maximum(0.,2.-2.*np.linalg.norm(mean,axis=1))))
    score=confidence(x,t,images,n,guide,span,pitch=pitch,angle=angle,relief=relief)
    protect=np.minimum(1.,stiffness*score)
    spread=ramp(start,full,sigma)
    a=spread*(1.-protect)
    if layers is not None:
        a*=ambiguous(x,t,images,span,pitch=pitch,**layers)
    w=smooth(g,a,max(1,k//10))
    weight=np.clip(w*(1.-guard*protect),0.,1.)
    # Diffuse only along unsupported arcs. Preserve the supported positions
    # as Dirichlet constraints so a rim cannot bleed through an adjacent fold.
    p=x.copy()
    alpha=relax*weight[:,None]
    for _ in range(k):
        p+=alpha*(g@p-p)
    shift=p-x
    if retention:
        drift=smooth(g,shift,k)
        shift-=drift*retention*weight[:,None]
    return shift,dict(steps=k,radiusMm=span*radius,mean=float(weight.mean()),
                      active=int((weight>.2).sum()),maximum=float(weight.max()))

