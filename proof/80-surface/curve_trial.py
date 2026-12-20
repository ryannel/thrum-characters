"""Fit shape along the visible curves of masks and depth breaks.

Each projected line contributes a scalar equation along its in-plane
normal. Extend the constraint along the viewing direction: a secondary
edge behind the visible one must not become a duplicate on the next step.
"""
import numpy as np
from base import unit,ramp
from depth.section import raster_camera
from depth.shell.occluding import edges,links,outline
from depth.shell.outline import constraints
from depth.shell.envelope import interpolate
from depth.shell.normal_fit import scalar


def observations(a,b,c,span,*,scale,reach,angle,limit,radius,thickness,internal,bias):
    if not len(a.xy) or not len(b.xy):return
    f,d,x=links(a,b,span*c.scale*angle)
    r,g,y=links(b,a,span*c.scale*angle)
    i=np.r_[np.arange(len(f)),r]
    j=np.r_[f,np.arange(len(r))]
    displacement=np.r_[d,g]/c.scale
    weight=.5*scale*np.r_[a.area,b.area]*ramp(.15,.83,np.r_[x,y])
    weight*=np.exp(-.5*(displacement/(span*reach))**2)
    if internal:
        size=np.minimum(a.jump[i],b.jump[j])/np.maximum(a.jump[i],b.jump[j])
        weight*=np.sqrt(size)
    valid=weight>1.e-5
    i,j,weight=i[valid],j[valid],weight[valid]
    start=a.xy[i]
    end=b.xy[j]
    view=unit(a.direction[i]+b.direction[j])
    normal=view[:,0,None]*c.R[0]-view[:,1,None]*c.R[1]
    near=a.near[i]
    q=c.unproject(np.column_stack([end,near]))
    ray=unit(c.unproject(np.column_stack([end,near+span*.025]))-q)
    axis=unit(normal-ray*scalar(ray,normal)[:,None])
    gap=scalar(q-c.unproject(np.column_stack([start,near])),axis)
    target=span*limit*np.tanh(gap/(span*limit))*bias
    count=int(np.ceil(thickness/radius))
    for k in range(-count,count+1):
        fraction=k*radius
        point=c.unproject(np.column_stack([start,near-span*fraction]))
        layers=np.exp(-.5*(fraction/thickness)**2)
        w=weight*layers
        if internal:
            w=w*ramp(.97,.32,np.abs(fraction)*span/np.minimum(a.jump[i],b.jump[j]))
        yield point,axis,target,w


def refine(v,t,images,span,*,radius=.057,pitch=.0045,angle=.038,limit=.042,
           thickness=.11,jump=.103,anchor=5.,oblique=.19,poles=.03,depth=.9,
           penalty=.15,gain=1.,reach=.106,back=.45,front=1.,blur=.017):
    rows=[]
    report={}
    for i,e in enumerate(images):
        c,m,sdf,z,n,valid,ratio=constraints(e,pitch*span)
        hit,bc,d=raster_camera(c,np.float32(c.project(v)),t,*m.shape[::-1],exterior_only=True)
        seen=hit>=0
        look=c.R[2]@images[0].camera.R.T
        perpendicular=ramp(.72,.97,np.max(np.abs(look)))
        weight=e.gain*(anchor if i==0 else 1.)*(1. if e.silhouette else poles)
        weight*=oblique+(1.-oblique)*perpendicular
        if look[2]<-.75:weight*=back
        if weight<=0:continue
        for internal in (False,True):
            if internal:
                if not depth:continue
                a=edges(d,seen,c.scale,span*jump)
                b=edges(z,(valid>.7)&m,c.scale,span*jump)
            else:
                sigma=max(1.,span*blur*c.scale)
                a=outline(seen,d,c.scale,radius=sigma)
                b=outline(m,z,c.scale,radius=sigma)
            rows.extend(observations(a,b,c,span,scale=weight*(depth if internal else 1.),
                  reach=reach,angle=angle,limit=limit,radius=radius,thickness=thickness,
                  internal=internal,bias=front if i==0 else 1.))
        report[e.name]=float(weight)
    if not rows:return np.zeros_like(v),report
    return gain*interpolate(v,rows,radius*span,penalty,samples=2.2),report
