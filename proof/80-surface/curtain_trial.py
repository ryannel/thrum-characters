"""An internal silhouette constrains a clipped volume, not just its closest edge."""
import numpy as np
from base import unit,ramp
from depth.section import raster_camera
from depth.shell.occluding import edges,links,outline,match_outline
from depth.shell.outline import constraints
from depth.shell.envelope import interpolate
from depth.shell.normal_fit import scalar


def planes(model,observed,c,span,*,radius,reach,angle,limit,depth):
    if not len(model.xy) or not len(observed.xy):return
    f,dist,agree=links(model,observed,span*c.scale*angle)
    b,dot,align=links(observed,model,span*c.scale*angle)
    i=np.r_[np.arange(len(f)),b]
    j=np.r_[f,np.arange(len(b))]
    error=np.r_[dist,dot]/c.scale
    direction=np.r_[agree,align]
    w=.5*np.r_[model.area,observed.area]*ramp(-.2,.87,direction)
    w*=np.exp(-.5*(error/(span*reach))**2)
    jump=np.minimum(model.jump[i],observed.jump[j])
    size=jump/np.maximum(model.jump[i],observed.jump[j])
    w*=np.sqrt(size)
    # The tangent plane in world space contains every point along this
    # camera ray. All samples inside the layer vote for one signed shift.
    u=model.xy[i]
    v=observed.xy[j]
    n=observed.direction[j]
    axis=n[:,0,None]*c.R[0]-n[:,1,None]*c.R[1]
    near=model.near[i]
    q=c.unproject(np.column_stack([v,near]))
    ray=unit(c.unproject(np.column_stack([v,near+span*.025]))-q)
    normal=unit(axis-ray*scalar(ray,axis)[:,None])
    layers=max(1,int(np.ceil(depth/radius)))
    for layer in range(layers+1):
        fraction=layer*radius
        z=near-span*fraction
        point=c.unproject(np.column_stack([u,z]))
        gap=scalar(q-point,normal)
        shift=span*limit*np.tanh(gap/(span*limit))
        fraction_weight=np.exp(-.5*(fraction/depth)**2)*ramp(1.05,.35,fraction*span/jump)
        yield point,normal,shift,w*fraction_weight


def refine(v,t,images,span,*,radius=.048,pitch=.0046,reach=.08,angle=.022,
           limit=.044,depth=.104,jump=.126,anchor=2.,lateral=.07,poles=.03,
           penalty=.135,support=.87,gain=.94):
    rows=[]
    report={}
    for i,e in enumerate(images):
        c,mask,sdf,z,n,valid,ratio=constraints(e,pitch*span)
        hit,bc,d=raster_camera(c,np.float32(c.project(v)),t,*mask.shape[::-1],exterior_only=True)
        measured=edges(z,(valid>.6)&mask,c.scale,span*jump)
        predicted=edges(d,hit>=0,c.scale,span*jump)
        alignment=np.max(np.abs(c.R[2]@images[0].camera.R.T))
        strength=lateral+(1.-lateral)*ramp(.82,.98,alignment)
        weight=e.gain*strength*(anchor if i==0 else 1.)*(1. if e.silhouette else poles)
        for p,a,u,w in planes(predicted,measured,c,span,radius=radius,reach=reach,
                               angle=angle,limit=limit,depth=depth):
            rows.append((p,a,u,w*weight))
        if support:
            # At the outer boundary, constrain the *existing* silhouette.
            # This trial is isolating interior layer corrections.
            rim=outline(hit>=0,d,c.scale,radius=max(1.,.02*c.scale*span))
            lock=match_outline(rim,rim,c,span)
            if lock is not None:
                p,a,u,w=lock
                rows.append((p,a,u,w*support*weight))
        report[e.name]=[len(predicted.xy),len(measured.xy)]
    if not rows:return np.zeros_like(v),report
    return gain*interpolate(v,rows,radius*span,penalty,samples=2.2),report
