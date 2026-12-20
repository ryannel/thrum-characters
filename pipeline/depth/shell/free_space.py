"""Directional clearance at observed depth steps, on one connected mesh.

The region between the camera and its first visible layer is empty. A
point violating that observation may move deeper, sideways behind a
nearer feature, or both. Find the shortest admissible correction in 3D.
Gather the neighbourhood of *all* layers, not just the first offending
triangle, so that a second ridge cannot follow the first one out.
"""
import numpy as np
import cv2
from scipy.spatial import cKDTree
from base import unit,ramp
from .normal_fit import scalar
from .screen import differential
from .outline import constraints
from .surface import normals,average
from .occluding import edges
from ..section import raster_camera


def conflict(v,c,ref,span,*,jump,reach,slack,clip):
    m,sdf,z,target,valid,ratio=ref
    ok=(valid>.62)&m
    step=1./c.scale
    layer=edges(z,ok,c.scale,max(jump*span,step*4.))
    if not len(layer.xy):return
    # Distance to an observed internal discontinuity. A silhouette
    # constrains shape separately and may have unknown background.
    pos=np.float32(c.project(v))
    x,y=np.rint(pos[:,:2]).astype(int).T
    h,w=ok.shape
    sel=np.flatnonzero((x>=0)&(x<w)&(y>=0)&(y<h))
    xy=y[sel],x[sel]
    violation=pos[sel,2]-z[xy]
    inside=ok[xy]&(violation>slack*span)
    ids=sel[inside]
    if not len(ids):return
    # Direction is from the foreground to the farther side of the edge.
    distance,which=cKDTree(layer.xy).query(pos[ids,:2])
    ix=layer.xy[which]
    g=layer.direction[which]
    signed=scalar(pos[ids,:2]-ix,g)
    weight=ramp(reach,reach*.38,distance*step/span)
    weight*=ramp(-.4,.95,signed)
    weight*=ramp(.0,.06,sdf[y[ids],x[ids]]*step/span)
    weight*=ramp(jump,2.1*jump,layer.jump[which]/span)
    weight*=ramp(slack,slack+.045,violation[inside]/span)
    weight*=ramp(.34,.14,(pos[ids,2]-layer.near[which])/span)
    keep=weight>.001
    if not np.any(keep):return
    ids=ids[keep]
    weight=weight[keep]
    # At a discontinuity the free region ends along a whole curtain
    # extending from the near layer to the far one. At intermediate
    # depths rays behind the nearer layer are already in shadow.
    a=which[keep]
    xy=ix[keep]-.57*g[keep]
    front=layer.near[a]+slack*span
    q=pos[ids]
    ray_end=c.unproject(np.column_stack([xy,np.minimum(q[:,2],front)]))
    retreat=c.unproject(np.column_stack([q[:,:2],z[y[ids],x[ids]]+slack*span]))
    lateral=ray_end-v[ids]
    axial=retreat-v[ids]
    # Round off the equidistant locus, not the reference edge.
    r=np.linalg.norm(lateral,axis=1)
    h=np.linalg.norm(axial,axis=1)
    t=ramp(-.031,.031,(r-h)/span)
    d=lateral+(axial-lateral)*t[:,None]
    length=np.linalg.norm(d,axis=1)
    reach=clip*span
    return ids,unit(d),reach*np.tanh(length/reach),weight


def fit(v,t,images,span,*,exterior=False,pitch=.006,jump=.136,reach=.116,
        slack=.067,clip=.047,anchor=2.,poles=.24,oblique=.88,penalty=.23,
        hold=.86,protect=.05,smooth=12,relax=.24):
    """Solve the active bounds together, protecting supported first hits."""
    if min(pitch,jump,reach,slack,clip,penalty,protect,span)<=0:
        raise ValueError('Nonpositive space constraint')
    pos=np.float32(v)
    matrix=np.zeros((len(v),3,3),'f')
    rhs=np.zeros_like(pos)
    mass=np.zeros(len(v),'f')
    log={}
    for i,e in enumerate(images):
        c,*ref=constraints(e,pitch*span)
        m,sdf,z,target,valid,ratio=ref
        alignment=np.max(np.abs(c.R[2]@images[0].camera.R.T))
        strength=oblique+(1.-oblique)*ramp(.76,.97,alignment)
        alpha=e.gain*strength*(1. if e.silhouette else poles)*(anchor if i==0 else 1.)
        row=conflict(pos,c,ref,span,jump=jump,reach=reach,slack=slack,clip=clip)
        if row is not None:
            ids,gap,size,confidence=row
            w=alpha*confidence
            mass[ids]+=w
            matrix[ids]+=gap[:,None,:]*gap[:,:,None]*w[:,None,None]
            rhs[ids]+=(size*w)[:,None]*gap
            log[e.name]=dict(count=len(ids),amount=float(w.sum()),maxMm=float(size.max()))
        if hold:
            q=np.float32(c.project(pos))
            h,w=m.shape
            x,y=np.rint(q[:,:2]).astype(int).T
            ids=np.flatnonzero((x>=0)&(x<w)&(y>=0)&(y<h))
            p=y[ids],x[ids]
            hit,_,d=raster_camera(c,q,t,w,h,exterior_only=exterior)
            visible=(hit[p]>=0)&m[p]&(valid[p]>.58)
            keep=visible&(np.abs(q[ids,2]-d[p])<2.*pitch*span)
            a=ids[keep]
            p=y[a],x[a]
            ray=unit(differential(c,q[a])[2])
            confidence=ramp(protect*1.6,protect*.3,np.abs(z[p]-q[a,2])/span)
            weight=hold*alpha*confidence
            # Preserve the apparent position of an observed feature.
            # A correction along that camera's ray remains possible.
            matrix[a]+=(np.eye(3)-ray[:,None,:]*ray[:,:,None])*weight[:,None,None]
    if not np.any(mass):return np.zeros_like(v),log
    g=average(t,len(v))
    fields=np.column_stack([matrix.reshape(-1,9),rhs,mass])
    for _ in range(smooth):
        fields=.45*fields+.55*(g@fields)
    lhs=fields[:,:9].reshape(-1,3,3)+np.eye(3)*penalty
    delta=np.linalg.solve(lhs,fields[:,9:12,None])[:,:,0]
    if relax:
        f=fields[:,-1]
        alpha=relax*(f/(f+penalty))[:,None]
        for _ in range(max(1,smooth//3)):
            delta+=alpha*(g@(pos+delta)-(pos+delta))
    return delta,log
