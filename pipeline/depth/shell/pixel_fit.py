"""First-hit pixel residuals for displacement of a connected triangle mesh.

Interpolate the real geometric normal at every observed pixel. Distribute
the error to its three corners using the same perspective-correct weights.
No transfer of a normal texture to the exported material is involved.
"""
import numpy as np
from base import unit,ramp
from ..section import raster_camera
from .normal_fit import scalar
from .outline import constraints


def difference(face,uv,t,n,mask,target,c,radius):
    """Residual after subtracting the broad local tilt at shared pixels.

    Filtering the signed error, with the same support and kernel for both
    images, gives exactly zero force on a faithful measurement. The fit
    still uses every valid original ray. No image alignment is fitted.
    """
    from raster import interp
    from .screen import lowpass
    src=np.zeros_like(target)
    ok=(face>=0)&mask
    src[ok]=unit(interp(n,t,face[ok],uv[ok]))
    src[ok]-=target[ok]@np.float32(c.R)
    return lowpass(src,ok,max(.6,radius*c.scale))


def accumulate(v,t,e,n,guide,span,pitch,margin,power,*,depth_scale=.16,chunk=128000,band=0.,tilt=1.,facing=0.,layers=None):
    c,mask,sdf,z,target,ok,_=constraints(e,pitch*span)
    pos=np.float32(c.project(v))
    face,uv,depth=raster_camera(c,pos,t,*mask.shape[::-1],exterior_only=True)
    valid=np.flatnonzero((face>=0)&mask&(ok>.5))
    if layers is not None:
        from .layer_support import consistency
        trust=consistency(z,depth,(face>=0)&mask&(ok>.5),span,c.scale,**layers)
    low=difference(face,uv,t,n,mask&(ok>.5),target,c,band*span) if band else None
    ray=np.float32(c.R[2])
    if getattr(c,"inverse_distance",0.):
        ray=unit(c.unproject(pos+[0.,0.,1.])-v).astype('f')
    guide=unit(guide*(1.-facing)+n*facing) if facing else guide
    incidence=np.clip(scalar(guide,ray) if ray.ndim==2 else guide@ray,0.,1.)
    # Accumulate normal and scalar evidence separately. Denominator here
    # is the mass of visible triangles before applying sensor confidence.
    result=np.zeros((len(v),6),'f')
    for start in range(0,len(valid),chunk):
        p=valid[start:start+chunk]
        tri=t[face.ravel()[p]]
        bar=uv.reshape(-1,2)[p]
        w=np.column_stack([1.-bar.sum(1),bar])
        def blend(value):
            if value.ndim==1:return (value[tri]*w).sum(1)
            return np.einsum('ijk,ij->ik',value[tri],w)
        model=unit(blend(n))
        local=target.reshape(-1,3)[p]
        observed=local@np.float32(c.R)
        dz=z.ravel()[p]-depth.ravel()[p]
        cosine=blend(incidence)
        rel=ramp(.5,1.,ok.ravel()[p])*np.clip(local[:,2]*1.6,0.,1.)
        rel*=ramp(-.45,.32,scalar(model,observed))
        if layers is not None:rel*=trust.ravel()[p]
        if margin>0.:
            rel*=ramp(.0,margin,sdf.ravel()[p]/(c.scale*span))
        confidence=(rel*cosine**power)/(1.+(dz/(depth_scale*span))**2)
        delta=observed-model
        if low is not None:
            delta+=(1.-tilt)*low.reshape(-1,3)[p]
        # The gradient of normalisation is a tangent projector. Compute
        # the source residual before averaging so the matching mesh has
        # zero load even when the vertex falls between several pixels.
        delta-=model*scalar(model,delta)[:,None]
        info=np.column_stack([np.ones(len(p),'f'),confidence,delta*confidence[:,None],
                              confidence*dz*cosine])
        for k in range(3):
            np.add.at(result,tri[:,k],info*w[:,k,None])
    count,confidence=result[:,:2].T
    ids=np.flatnonzero(confidence>1.e-10)
    pixel_mass=confidence[ids,None]
    delta=result[ids,2:5]/pixel_mass
    shift=result[ids,5]/pixel_mass[:,0]
    # Subpixel support is useful but should not beat a fully visible area.
    w=e.gain*pixel_mass[:,0]/np.maximum(count[ids],1.)
    return ids,w,delta,shift,len(valid)


def observations(v,t,images,guide,n,pitch,span,*,power,margin,**options):
    for k,e in enumerate(images):
        ids,w,delta,dz,total=accumulate(v,t,e,n,guide,span,pitch/span,margin,power,**options)
        yield k,ids,w,unit(n[ids]+delta),dz

