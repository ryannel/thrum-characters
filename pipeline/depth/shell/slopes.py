"""Recover detail in the calibrated cameras and move one shared surface.

Solve for incremental depth on fixed rays. Only unobstructed neighbours
contribute slope differences. The signed height delta is converted to a
normal displacement before pooling the votes. A hidden point receives no
vote. No view is painted on the mesh, even in the preview.
"""
from scipy.fft import dctn,idctn
import cv2
import numpy as np
from base import unit,ramp
from raster import sample
from .match import raster_normals,blur
from .surface import normals,average
from .outline import constraints
from ..registration import distance


def correction(height,actual,measured,use,scale,length,*,slope=3.,distance=None):
    """Least squares height correction with a screened Neumann condition.

    Subtract the slope of the *rendered normals*. A correct surface is a
    fixed point even under interpolation or at a pixel grid boundary.
    At a range discontinuity do not differentiate across the two sheets.
    """
    if not (scale>0 and length>0 and slope>0):
        raise ValueError('Nonpositive integration scale')
    rhs=np.zeros_like(height,'f')
    for axis,sign in ((1,-1),(0,1)):
        a,b=[(slice(None),s) if axis else (s,slice(None)) for s in (slice(None,-1),slice(1,None))]
        def vector(n):
            num=n[a][...,1-axis]+n[b][...,1-axis]
            den=.5*(n[a][...,2]+n[b][...,2])
            return num*(.5*sign)/np.maximum(den,1./slope),den
        g,co=vector(actual)
        f,cm=vector(measured)
        wt=use[a]&use[b]&(co>.0)&(cm>.0)
        # A step inconsistent with the visible tangent signifies occlusion.
        jump=np.abs((height[b]-height[a])*scale-g)
        confidence=ramp(.0,.30,np.minimum(co,cm))*ramp(2*slope,.35*slope,jump)
        flux=np.where(wt,(f-g)*(confidence/scale),0.)
        rhs[a]-=flux
        rhs[b]+=flux
    def spectrum(k):
        return 4*np.sin(np.arange(k,dtype='f')*(np.pi/(2*k)))**2
    alpha=1./(length*scale)**2
    den=spectrum(len(height))[:,None]+spectrum(height.shape[1])[None]+alpha
    if distance is not None:
        rhs+=alpha*np.where(use,distance,0)
    return idctn(dctn(rhs,workers=2)/den,workers=2)


def mean(value,mask,radius):
    w=blur(np.float32(mask),radius)
    return blur(np.where(mask,value,0.).astype('f'),radius)/np.maximum(w,.05)


def vote(v,t,n,guide,e,span,*,pitch,reach,power,window,slope,depth,margin,axis=None):
    c,m,sdf,z,target,valid,ratio=constraints(e,pitch*span)
    actual,seen,d=raster_normals(c,m.shape[::-1],v,t,n)
    use=seen & m & (valid>.6) & (target[:,:,2]>0.)
    dist=None
    if depth:
        maxstep=span*.072
        dist=depth*maxstep*np.tanh((z-d)/maxstep)
    lift=correction(d,actual,target,use,c.scale,reach*span,slope=slope,distance=dist)
    # Choose the supporting view at a coarser scale than the detail being
    # reconstructed. Per-pixel weights based on the fine normals flicker
    # across a crease and can produce an extra fold beside the real one.
    radius=window*span*c.scale
    weight=ramp(.04,.48,actual[...,2])*ramp(.04,.4,target[...,2])
    if axis is None:
        incidence=.5*(mean(actual[...,2],seen,radius)+mean(target[...,2],m,radius))
        weight*=np.maximum(0.,incidence)**power
    if margin:
        # Projected support must continue across the measured patch. A
        # grazing sliver can constrain width without authoring relief.
        observed=np.minimum(sdf,distance(seen))/(c.scale*span)
        weight*=use*ramp(.08*margin,margin,observed)
    else:
        weight*=use*ramp(.4,2.,sdf)
    weight/=1.+((d-z)/(.24*span))**2
    p=c.project(v).astype('f')
    x,y,a=p.T
    co=guide@c.R[2]
    small=n@c.R[2]
    h,w=m.shape
    visible=(x>=0)&(x<w-1)&(y>=0)&(y<h-1)&(co>.04)&(small>0.)
    ids=np.flatnonzero(visible)
    uv=p[ids,:2]
    separation=sample(d,uv,cv2.INTER_NEAREST)-a[ids]
    gap=abs(separation)*c.scale
    reliability=ramp(3.2,1.1,gap)*ramp(.05,.46,small[ids])
    local=sample(weight,uv)*reliability
    if axis is not None:
        local*=np.clip(axis[ids]@c.R[2],0.,1.)**power
    return ids,local*e.gain,sample(lift,uv),np.minimum(small[ids],co[ids])


def fit(v,t,images,span,free,*,pitch=.006,reach=.08,power=9,window=.125,slope=3.,
        depth=0.,smoothing=4,authority=2.,floor=.007,bound=.045,relax=0.,
        margin=0.,diffusion=0,spatial=False,ray=0.,limit=None):
    n=normals(v,t)
    g=average(t,len(v))
    guide=n
    for _ in range(smoothing):
        guide=g@guide
    guide=unit(guide)
    axis=None
    if spatial:
        from .field_axis import field_axis
        axis=field_axis(v,t,span*window)
    weight=np.zeros(len(v))
    motion=np.zeros_like(v,dtype=float)
    peak=np.zeros_like(weight)
    info={}
    for k,e in enumerate(images):
        ids,w,lift,incidence=vote(v,t,n,guide,e,span,pitch=pitch,reach=reach,power=power,
                     window=window,slope=slope,depth=depth,margin=margin,axis=axis)
        if k==0:w*=authority
        weight[ids]+=w
        # A camera-aligned displacement preserves the screen coordinates
        # of every vertex, including under perspective. The complementary
        # normal displacement is the minimum-motion linearization.
        if limit is not None:
            lift=limit*span*np.tanh(lift/(limit*span))
        d=lift*incidence
        contribution=d[:,None]*guide[ids]
        if ray:
            c=e.camera
            along=c.R[2]
            if getattr(c,'inverse_distance',0.):
                p=c.project(v[ids])
                along=c.unproject(p+[0.,0.,1.])-v[ids]
            contribution=contribution*(1.-ray)+along*(ray*lift)[:,None]
        motion[ids]+=w[:,None]*contribution
        peak[ids]=np.maximum(peak[ids],w)
        info[e.name]=dict(reached=int((w>floor).sum()),rawMm=float(np.sum(w*np.abs(d))/(1.e-10+w.sum())))
    for _ in range(diffusion):
        motion=.4*motion+.6*(g@motion)
        weight=.4*weight+.6*(g@weight)
    result=motion/np.maximum(weight+floor,1.e-12)[:,None]
    if relax:
        result=(1.-relax)*result+relax*(g@result)
    magnitude=np.linalg.norm(result,axis=1)
    out=bound*span*np.tanh(magnitude/(bound*span))*free
    seen=weight>floor
    info['seen']=int(seen.sum())
    if seen.any():
        info['dominance']=float(np.median(peak[seen]/weight[seen]))
    return unit(result)*out[:,None],info
