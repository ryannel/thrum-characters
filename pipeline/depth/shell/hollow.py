"""Carve observed air along a change of layer before extracting the surface.

Points of an existing solid can be trapped between two competing outer
surfaces. Moving only the first triangle along each ray leaves a pile-up
directly behind it. Here the observation applies to a whole interval.
"""
import numpy as np
from scipy.spatial import cKDTree
from base import ramp
from .occluding import edges
from .outline import constraints
from .normal_fit import scalar
from ..section import raster_camera


def barrier(z,ok,c,span,*,jump,reach):
    """Strength and near limit of the empty interval, on the far side only."""
    p=span*c.scale
    layer=edges(z,ok,c.scale,max(jump*span,4./c.scale))
    weight=np.zeros_like(z,'f')
    near=np.zeros_like(z,'f')
    if len(layer.xy):
        y,x=np.nonzero(ok)
        q=np.column_stack([x,y])
        dist,idx=cKDTree(layer.xy).query(q,distance_upper_bound=reach*p)
        found=np.flatnonzero(idx<len(layer.xy))
        k=idx[found]
        signed=scalar(q[found]-layer.xy[k],layer.direction[k])/p
        d=dist[found]/p
        # Reject extensions of isolated edge endpoints and the near side.
        w=ramp(-.5/p,1./p,signed)*ramp(reach,reach*.38,d)
        w*=ramp(jump,jump*2.,layer.jump[k]/span)
        w*=ramp(jump*.35,jump,(layer.near[k]-z[y[found],x[found]])/span)
        w*=ramp(.22,.91,signed/np.maximum(d,.1/p))
        weight[y[found],x[found]]=w
        near[y[found],x[found]]=layer.near[k]
    return weight,near


def carve(occ,origin,step,v,t,images,span,*,pitch=.006,jump=.153,reach=.175,
          slack=.053,soft=.032,protect=.04,hold=.63,gain=1.35,fraction=.38):
    """Fuse only supported free-space votes, keeping observed adjacent layers.

    At each voxel choose the strongest calibrated constraint in each
    direction. Repeating an image must never increase its weight.
    """
    if min(step,span,pitch,jump,reach,soft,protect)<=0 or min(slack,hold,gain)<0. or not 0.<=fraction<=1.:
        raise ValueError('Invalid distance or influence')
    nz=np.nonzero(occ>0.)
    xyz=np.float32(origin+step*np.column_stack(nz))
    keep=np.zeros(len(xyz),'f')
    remove=np.zeros_like(keep)
    record={}
    for e in images:
        c,mask,sdf,z,target,valid,ratio=constraints(e,pitch*span)
        ok=(valid>.62)&mask
        power,edge=barrier(z,ok,c,span,jump=jump,reach=reach)
        power*=ramp(.0,.06,sdf/(span*c.scale))
        h,w=ok.shape
        hit,_,d=raster_camera(c,np.float32(c.project(v)),t,w,h)
        # Evidence for keeping a visible surface needs both measured and
        # rendered depths, and fades towards a grazing angle.
        supports=ramp(protect*1.65,protect*.5,np.abs(d-z)/span)*ok*(hit>=0)
        supports*=ramp(.05,.7,target[...,2])
        applied=0
        for start in range(0,len(xyz),160000):
            q=np.float32(c.project(xyz[start:start+160000]))
            x,y=np.rint(q[:,:2]).astype(int).T
            ix=np.flatnonzero((x>=0)&(y>=0)&(x<w)&(y<h))
            p=y[ix],x[ix]
            depth=q[ix,2]
            ids=start+ix
            f=supports[p]*ramp(protect*2.,0.,np.abs(d[p]-depth)/span)
            keep[ids]=np.maximum(keep[ids],f)
            force=power[p]*ramp(slack-soft,slack+soft,(depth-z[p])/span)
            # Do not let a rear observation reach past its own near layer.
            force*=ramp(.25,.06,(depth-edge[p])/span)
            remove[ids]=np.maximum(remove[ids],force)
            applied+=int((force>.5).sum())
        record[e.name]=applied
    proposed=np.minimum(1.,gain*remove)
    delta=fraction*occ[nz]*np.maximum(0.,proposed-hold*keep)
    out=occ.copy()
    out[nz]-=delta
    return out,dict(views=record,volumeMm3=float(delta.sum()*step**3),voxels=int((delta>.5).sum()))

