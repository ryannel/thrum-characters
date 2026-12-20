"""Limits implied by the reference silhouettes alone, before solving shape.

Intersect the convex visual cones of every *other* sensor in world space.
Convexifying an outline and adding a pixel margin can only enlarge the
possible set. A measured pixel still outside its projection cannot belong
to a single object that respects all those outlines in these cameras.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull,HalfspaceIntersection
from ..visual_hull import vertices
from base import unit


def cone(camera,mask,padding=1.):
    """World half spaces for an expanded silhouette, pinhole or parallel."""
    if padding<0:
        raise ValueError('Negative uncertainty')
    xy = vertices(mask).astype('d')
    if len(xy)<3:
        raise ValueError('An outline needs nonzero area')
    axis = np.roll(xy,-1,axis=0)-xy
    side = unit(axis[:,::-1]*[1.,-1.])
    center = xy.mean(0)
    side *= np.sign(np.sum(side*(xy-center),axis=1))[:,None]
    offset = xy+side*padding
    z = camera.offset[2]
    def lift(x,h):
        return camera.unproject(np.column_stack([x,np.full(len(x),h)]))
    start = lift(offset,z)
    planes = unit(np.cross(lift(offset+axis,z)-start,lift(offset,z+1.)-start))
    inside = camera.unproject(np.r_[center,z])
    planes *= np.sign(np.sum(planes*(start-inside),axis=1))[:,None]
    if np.any(np.linalg.norm(planes,axis=1)<.9999):
        raise ValueError('Degenerate pencil of rays')
    return np.column_stack([planes,-np.sum(planes*start,axis=1)])


def interior(bounds):
    result = linprog([0.,0.,0.,-1.],np.c_[bounds[:,:3],np.ones(len(bounds))],-bounds[:,3],
                     bounds=(None,None),method='highs')
    if not result.success or result.x[3]<=1.e-7:
        raise ValueError('No common interior for these cameras')
    return result.x


def allowed(points,camera,shape):
    """Test exact pixel centres using the support lines of the projected hull."""
    pos=camera.project(points)
    if np.any(1.-getattr(camera,'inverse_distance',0.)*(pos[:,2]-camera.offset[2])<=0.):
        raise ValueError('Scene overlaps the focal plane')
    planes=ConvexHull(pos[:,:2]).equations
    y=np.arange(shape[0])
    low=np.zeros_like(y,dtype='d')
    high=np.full_like(low,shape[1]-1)
    for a,b,c in planes:
        r=1.e-7-(b*y+c)
        if abs(a)<1.e-12:
            high[r<0]=-1.
        elif a>0.:
            high=np.minimum(high,r/a)
        else:
            low=np.maximum(low,r/a)
    x=np.arange(shape[1])
    return (x>=low[:,None])&(x<=high[:,None])


@dataclass
class Cones:
    bounds: np.ndarray
    labels: list
    point: np.ndarray

    @classmethod
    def collect(cls,images,*,padding=1.):
        if len(images)<2:
            raise ValueError('Need multiple directions for a bounded volume')
        all_planes=[cone(e.camera,e.domain,padding) for e in images]
        labels=[e.name for e,p in zip(images,all_planes) for _ in p]
        planes=np.vstack(all_planes)
        return cls(planes,labels,interior(planes))

    def feasible(self,camera,shape,extra=0.):
        if extra<0.:
            raise ValueError('Negative slack')
        b=self.bounds.copy()
        b[:,-1]-=extra
        volume=HalfspaceIntersection(b,self.point[:3])
        return allowed(volume.intersections,camera,shape)

    def witness(self,camera,xy):
        """Least simultaneous plane relaxation for this ray, in model units."""
        start=camera.unproject(np.r_[xy,camera.offset[2]])
        direction=camera.unproject(np.r_[xy,camera.offset[2]+1])-start
        n=self.bounds[:,:3]
        offset=n@start+self.bounds[:,3]
        a=n@direction
        lp=linprog([0.,1.],np.c_[a,-np.ones(len(a))],-offset,bounds=(None,None),method='highs')
        if not lp.success:
            raise ValueError('Unbounded ray or degenerate views')
        ids=np.flatnonzero(lp.ineqlin.marginals< -1.e-8)
        return dict(xy=[int(x) for x in xy],requiredMm=float(lp.x[1]),
                    walls=[dict(peer=self.labels[k],plane=self.bounds[k].tolist(),
                                slope=float(a[k]),offset=float(offset[k])) for k in ids])

