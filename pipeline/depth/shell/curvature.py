"""Integrate measured changes of slope into an overlapping 3D correction.

The same screen-plane tangent at one ray can imply different inclines on
opposite sides of a pinhole frame. Transform both observations at the
current point. Keep the low-frequency correction continuous in world
space instead of changing individual wrinkles or copying measured normals.
"""
import numpy as np
from base import unit,ramp
from .normal_fit import scalar
from .match import raster_normals
from .surface import normals
from .slopes import correction
from .envelope import interpolate
from .outline import constraints
from .screen import differential,lowpass


def incline(c,z,n):
    """Effective normal in orthometric image X, -Y and inverse-ray depth."""
    k=getattr(c,'inverse_distance',0.)
    aspect=getattr(c,'aspect',1.)
    if not k and aspect==1.:return n
    ans=n.copy()
    scale=1.-k*(z-c.offset[2])
    ans[...,0]=n[...,0]*scale
    ans[...,1]=n[...,1]*(scale/aspect)
    if k:
        v,u=np.ogrid[:z.shape[0],:z.shape[1]]
        ans[...,2]+=k/c.scale*((v-c.center[1])*n[...,1]/aspect-(u-c.center[0])*n[...,0])
    return ans


def votes(v,t,n,e,span,*,exterior,pitch,stride,radius,slope,reach,limit,depth,
          power,margin,protect,weak):
    c,m,sdf,z,target,valid,ratio=constraints(e,pitch*span)
    actual,seen,d=raster_normals(c,m.shape[::-1],v,t,n,exterior_only=exterior)
    use=seen&m&(valid>.55)
    size=span*c.scale
    s=max(1,int(round(stride*size)))
    y,x=np.array(np.where(use[s//2::s,s//2::s]))*s+s//2
    if not len(x):return None
    ids=y,x
    pred=incline(c,d,actual)
    goal=incline(c,d,target)
    request=None
    if depth:
        window=span*reach
        request=depth*window*np.tanh((z-d)/window)
    lift=correction(d,pred,goal,use,c.scale,reach*span,slope=slope,distance=request)
    cos=np.minimum(pred[ids][:,2],goal[ids][:,2])
    weight=ramp(.1,.57,cos)*ramp(0.,margin,sdf[ids]/size)
    weight*=np.clip(cos,0.,1.)**power
    weight/=np.sqrt(1.+((d[ids]-z[ids])/(span*.126))**2)
    if protect:
        # Source dispersion on the same rays. Locally structured areas
        # can lock the existing shape without driving a conflicting vote.
        mu=lowpass(target,use,max(.9,protect*size))[ids]
        signal=np.sqrt(np.maximum(0.,1.-scalar(mu,mu)))
        allow=weak+(1.-weak)*ramp(.28,.067,signal)
    else:allow=1.
    q=np.stack((x,y,d[ids]),axis=1)
    p=c.unproject(q)
    u,w,ray=differential(c,q)
    area=s*s/np.maximum(np.linalg.norm(np.cross(u,w),axis=1),1.e-6)
    weight*=area/(np.sqrt(2.*np.pi)*radius*span)
    normal=unit(actual[ids]+target[ids])@np.float32(c.R)
    change=limit*span*np.tanh(lift[ids]/(limit*span))
    delta=change*scalar(normal,ray)*allow
    keep=(weight>0.)&np.isfinite(delta)
    return np.float32(p[keep]),normal[keep],delta[keep],weight[keep]


def fit(v,t,images,span,*,exterior=False,pitch=.012,stride=.029,radius=.08,
        slope=2.2,reach=.243,limit=.052,depth=0.,power=2.,margin=.12,protect=.045,
        weak=.14,anchor=1.5,poles=.55,penalty=.42,project=.68):
    """Fit displacement to supported curvature at an intermediate scale."""
    if min(span,pitch,stride,radius,reach,limit,slope,margin,penalty)<=0.:
        raise ValueError('Nonpositive curvature scale')
    n=normals(v,t)
    rows=[]
    report={}
    for i,e in enumerate(images):
        row=votes(v,t,n,e,span,exterior=exterior,pitch=pitch,stride=stride,
            radius=radius,slope=slope,reach=reach,limit=limit,depth=depth,power=power,
            margin=margin,protect=protect,weak=weak)
        if row is None:continue
        p,a,d,w=row
        gain=e.gain*(anchor if i==0 else 1.)*(1. if e.silhouette else poles)
        if len(p):
            rows.append((p,a,d,w*gain))
            report[e.name]=dict(count=len(p),requestMm=np.percentile(abs(d),[50,95,100]).tolist())
    move=interpolate(v,rows,radius*span,penalty) if rows else np.zeros_like(v)
    if project:
        from .field_axis import field_axis
        direction=field_axis(v,t,span*radius,samples=1.8)
        move=move*(1.-project)+project*direction*scalar(direction,move)[:,None]
    return move,report

