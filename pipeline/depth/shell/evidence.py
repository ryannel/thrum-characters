"""Retain changes supported by fixed-camera, first-hit measurements.

A proposal and a snapshot have the same topology. For each visible ray,
estimate how far to go along the proposal by a secant approximation to
the image loss. Accumulate the two coefficients over actual footprints on
both meshes. No vertex or pixel can pick a different reference position.
"""
import numpy as np
from base import unit,ramp
from raster import interp
from ..section import raster_camera
from .surface import normals,average
from .match import dot
from .outline import constraints
from .fairing import smooth,iterations


def render(v,t,n,c,shape):
    face,uv,z=raster_camera(c,np.float32(c.project(v)),t,*shape[::-1],exterior_only=True)
    mask=face>=0
    field=np.zeros((*shape,3),'f')
    field[mask]=unit(interp(np.float32(n@c.R.T),t,face[mask],uv[mask]))
    return field,z,mask,face,uv


def loss(a,b,target,z,domain,valid,*,sigma,detail,depth,band,outline):
    """Terms B,A for L(u)=L(0)-2Bu+Au². Invalid sensor samples abstain.

    Coverage changes are discrete. A newly covered reference or removed
    spill votes for u=1, and its inverse votes for u=0. The near side
    cannot gain credit by covering up a bad depth with background.
    """
    inside=domain&(valid>.55)
    same=inside&a[2]&b[2]
    want=np.where(same[...,None],target-a[0],0.).astype('f')
    delta=np.where(same[...,None],b[0]-a[0],0.).astype('f')
    w=np.stack((dot(delta,want),dot(delta,delta)),axis=-1)
    if detail>0.:
        from .screen import lowpass
        da=delta-lowpass(delta,same,sigma)
        db=want-lowpass(want,same,sigma)
        w+=detail*same[...,None]*np.stack((dot(da,db),dot(da,da)),axis=-1)
    if depth>0.:
        # Absolute range is less reliable than projected feature position.
        # Downweight both endpoints equally at conflicting range steps.
        d0=np.where(same,z-a[1],0.)/band
        d1=np.where(same,z-b[1],0.)/band
        h=d0-d1
        factor=depth/(1.+.5*(d0*d0+d1*d1))
        w[...,0]+=factor*d0*h
        w[...,1]+=factor*h*h
    changed=(a[2]!=b[2])&(inside|~domain)
    w[changed,0]=outline*(b[2][changed]==domain[changed])
    w[changed,1]=outline
    return w


def share(result,projection,w,coefficient,t):
    _,_,seen,face,uv=projection
    mask=seen&(w[...,1]>0.)
    tri=t[face[mask]]
    bary=uv[mask]
    weights=np.column_stack([1.-bary.sum(axis=1),bary])
    values=w[mask]*coefficient[mask,None]
    for i in range(3):
        # Linear lumping of pixel mass. A duplicated half-edge is not
        # extra evidence and a second hit is never included.
        idx=tri[:,i]
        for j in range(2):
            result[:,j]+=np.bincount(idx,values[:,j]*weights[:,i],minlength=len(result))


def check(start,end,t,images,span,*,pitch=.0065,radius=.042,scale=.033,
          detail=1.4,depth=.09,band=.095,outline=1.,anchor=1.,bias=0.,
          settle=.25,exponent=1.,confirm=False):
    """Choose one fraction per neighbourhood, not one fraction per view."""
    if (start.shape!=end.shape or min(span,pitch,radius,scale,band,anchor,exponent)<=0.
            or min(depth,detail,outline)<0. or not 0.<=settle<=1. or not 0.<=bias<=1.):
        raise ValueError('Invalid proposal comparison')
    acc=np.zeros((len(end),2),'d')
    n0,n1=normals(start,t),normals(end,t)
    audit={}
    g=average(t,len(end))
    k=iterations(start,t,radius*span)
    witness=np.zeros(len(end),'f')
    for i,e in enumerate(images):
        c,m,sdf,z,target,valid,ratio=constraints(e,pitch*span)
        a=render(start,t,n0,c,m.shape)
        b=render(end,t,n1,c,m.shape)
        w=loss(a,b,target,z,m,valid,sigma=max(.65,scale*span*c.scale),
               detail=detail,depth=depth,band=band*span,outline=outline)
        coef=(anchor if not i else 1.)/(c.scale*c.scale)
        weights=coef/np.maximum(np.float32(a[2])+b[2],1.)
        local=np.zeros_like(acc) if confirm else acc
        share(local,a,w,weights,t)
        share(local,b,w,weights,t)
        if confirm:
            acc+=local
            # A grazing view which cannot distinguish the two layers
            # should not undo strong direct evidence in a clearer view.
            # Require the proposal to improve that camera and land on the
            # observed surface orientation over an actual neighbourhood.
            good=np.float32((valid>.55)&m&b[2])
            angles=dot(target,b[0])
            aligned=ramp(np.cos(np.pi/6),np.cos(np.pi/12),angles)
            facing=ramp(.1,.6,b[0][...,2])
            check=np.empty_like(w)
            check[...,0]=good*aligned*facing
            check[...,1]=good
            fit=np.zeros_like(acc)
            share(fit,b,check,weights,t)
            proof=smooth(g,np.float32(np.column_stack([local,fit])),max(2,k//3))
            agreement=proof[:,2]/np.maximum(proof[:,3],1.e-9)
            supported=np.clip(proof[:,0]/np.maximum(proof[:,1],1.e-9),0.,1.)
            strength=ramp(.16,.77,agreement)*ramp(.0001,.001,proof[:,1]/(span*span)*1.e3)
            witness=np.maximum(witness,strength*supported)
        delta=w[...,1]-2*w[...,0]
        audit[e.name]=dict(improved=int(np.sum(delta<0)),worse=int(np.sum(delta>0)),
                           change=float(np.sum(delta,dtype=float)*coef),
                           changedCoverage=int(np.sum(a[2]!=b[2])))
    estimate=smooth(g,np.float32(acc),k)
    fraction=np.divide(estimate[:,0],estimate[:,1],out=np.zeros(len(end),'f'),where=estimate[:,1]>1.e-11)
    fraction=np.clip(fraction,0.,1.)**exponent
    fraction=smooth(g,np.maximum(witness,fraction),round(k*settle))
    fraction=bias+(1.-bias)*fraction
    # Return the correction from the CURRENT candidate towards the snapshot.
    shift=(1.-fraction[:,None])*(start-end)
    return shift,dict(views=audit,mean=float(fraction.mean()),
                      retained=np.percentile(fraction,[10,50,90]).tolist(),
                      changed=int(np.sum(np.linalg.norm(shift,axis=1)>.0005*span)))

