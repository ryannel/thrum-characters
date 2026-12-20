"""Keep relief from growing a second contour across an earlier occlusion.

A fitted silhouette constrains a half-space, not just its tangent sample.
At an internal edge this half-space ends at the far layer. A new point
slipping around the first tangent would otherwise become a second outline.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from base import unit,ramp
from ..section import raster_camera
from .occluding import edges,outline,links
from .outline import constraints
from .normal_fit import scalar
from .surface import average


@dataclass
class Planes:
    index: np.ndarray
    axis: np.ndarray
    maximum: np.ndarray
    confidence: np.ndarray

    def restrict(self,v,change):
        # Only oppose an increase of violation. A move towards the
        # measurement is allowed even if the initial sample is outside.
        pos=scalar(v[self.index],self.axis)
        room=np.maximum(0.,self.maximum-pos)
        excess=np.maximum(0.,scalar(change[self.index],self.axis)-room)
        return excess*self.confidence


def constrain(v,c,a,b,span,*,radius=.076,match=.064,slab=.72,scale=1.,outer=False):
    """Match only contours with comparable sign, location and orientation."""
    if not len(a.xy) or not len(b.xy):return None
    size=span*c.scale
    j,dist,cos=links(a,b,.055*size)
    agreement=ramp(.43,.92,cos)*ramp(match*1.6,match*.4,dist/size)
    if not outer:
        ratio=np.minimum(a.jump,b.jump[j])/np.maximum(a.jump,b.jump[j])
        agreement*=ramp(.16,.48,ratio)
    keep=agreement>.025
    if not keep.any():return None
    q=c.project(v)
    # Query against every measured contour, including a rejected neighbour.
    # An ambiguous crossing may not inherit a more distant edge's vote.
    dist,i=cKDTree(a.xy).query(q[:,:2],distance_upper_bound=radius*size)
    sel=np.flatnonzero(i<len(a.xy))
    sel=sel[keep[i[sel]]]
    ix=i[sel]
    z=a.near[ix]-q[sel,2]
    reach=radius*span
    wt=agreement[ix]*ramp(reach,reach*.45,dist[sel]/c.scale)
    if not outer:
        # Keep the sheet behind the tangent as well as today's first
        # intersection. The background layer must retain its freedom.
        wt*=ramp(-reach,-.2*reach,z)*ramp(a.jump[ix]*slab,a.jump[ix]*slab*.74,z)
    else:
        wt*=ramp(.30*span,.125*span,np.abs(z))
    active=wt>.01
    sel,ix=sel[active],ix[active]
    n=unit(a.direction[ix]+b.direction[j[ix]])
    ref=c.unproject(np.column_stack([b.xy[j[ix]],a.near[ix]]))
    farther=c.unproject(np.column_stack([b.xy[j[ix]],a.near[ix]-span*.02]))
    ray=unit(ref-farther)
    across=n[:,0,None]*c.R[0]-n[:,1,None]*c.R[1]
    normal=unit(across-ray*scalar(ray,across)[:,None])
    return Planes(sel,normal,scalar(ref,normal),np.minimum(1.,wt[active]*scale))


def bind(v,t,images,span,*,pitch=.0048,jump=.078,outer=.32,
         oblique=.24,exterior=False,poles=.12,**options):
    rows=[]
    report={}
    for e in images:
        c,mask,sdf,z,n,valid,ratio=constraints(e,pitch*span)
        hit,bc,d=raster_camera(c,np.float32(c.project(v)),t,*mask.shape[::-1],exterior_only=exterior)
        level=max(jump*span,5./c.scale)
        model=edges(d,hit>=0,c.scale,level)
        observed=edges(z,(valid>.6)&mask,c.scale,level)
        alignment=np.max(np.abs(c.R[2]@images[0].camera.R.T))
        strength=oblique+(1.-oblique)*ramp(.76,.97,alignment)
        if not e.silhouette:strength*=poles
        count=0
        for a,b,w,rim in [(model,observed,1.,False),
                         (outline(hit>=0,d,c.scale),outline(mask,z,c.scale),outer,True)]:
            if w<=0:continue
            row=constrain(v,c,a,b,span,scale=w*strength,outer=rim,**options)
            if row is not None:
                rows.append(row)
                count+=len(row.index)
        report[e.name]=count
    return rows,report


def respect(v,tri,change,rows,*,smooth=2,strength=1.,continuous=False):
    """Joint projection without a camera ordering bias."""
    if not 0.<=strength<=1.:raise ValueError('Invalid projection amount')
    delta=np.zeros_like(change)
    weight=np.zeros(len(v))
    for row in rows:
        excess=row.restrict(v,change)
        delta[row.index]+=row.axis*excess[:,None]
        weight[row.index]+=row.confidence*(excess>0.)
    delta/=np.maximum(1.,weight)[:,None]
    if smooth:
        g=average(tri,len(v))
        mean=delta
        for _ in range(smooth):
            mean=.5*(mean+g@mean)
        delta=mean if continuous else .5*(mean+delta)
    return change-delta*strength
