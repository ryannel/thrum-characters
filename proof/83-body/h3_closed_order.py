"""A closed, single exit per front ray control with exact accepted cameras.

The first stamp is unchanged. The second observation proposes a back
surface using the original head field. Subsequent observations can move
only hidden points along the original parallel front rays.
"""
from dataclasses import replace
import numpy as np
from scipy import ndimage as ndi
from h3_closure import on_grid,surface
from depth import accumulate
from depth.locks import Lock
from depth.section import raster_camera
from depth.shell.boundary import loop
from sculpt.sequence import WorldLocks


def chart(front,camera,pixels):
    """Certify a one-to-one projection by integer orientation and winding.

    On this sensor, both integer pixels and rim midpoints are represented
    exactly on the half grid. All triangles wind the same way. Each regular
    point has as many preimages as the winding of the simple outer polygon
    since all contributions from the interior edges cancel. The proof is
    specific to this chart, and does not apply to a free triangulation.
    """
    if not np.array_equal(camera.R,np.eye(3)) or getattr(camera,'inverse_distance',0.):
        raise ValueError('Require a parallel frontal chart')
    xy=camera.project(front.xyz)[:,:2]*2
    q=xy.astype(np.int64)
    if not np.array_equal(q,xy) or len(np.unique(q,axis=0))!=len(q):
        raise ValueError('Inexact or repeated footprint')
    t=front.faces
    a,b,c=q[t.T]
    d,e=b-a,c-a
    area=d[:,0]*e[:,1]-d[:,1]*e[:,0]
    if np.any(area>=0) or np.any(np.all(t>=pixels,axis=1)):
        raise ValueError('Fold or face consisting solely of rim points')
    # Check that rounding to the GLB coordinate format preserved the two
    # ordered grid axes, and every projected triangle in world space.
    for i,sign in enumerate((1,-1)):
        values=sign*front.xyz[:,i]
        _,idx,inv=np.unique(q[:,i],return_index=True,return_inverse=True)
        if np.any(np.diff(values[idx])<=0) or np.any(values[idx][inv]!=values):
            raise ValueError('Non-monotone world coordinates')
    p,r,s=front.xyz[t.T,:2]
    d,e=r-p,s-p
    if np.any(d[:,0]*e[:,1]<=d[:,1]*e[:,0]):
        raise ValueError('Fold in the exported front')
    graph=surface.graph(t,len(q))
    if np.any(graph.data!=1):
        raise ValueError('Repeated directed edge')
    boundary=loop(t,len(q))
    if not np.array_equal(np.sort(boundary),np.arange(pixels,len(q))):
        raise ValueError('Unexpected front boundary')
    if np.count_nonzero(np.sum(t>=pixels,axis=1)==2)!=len(boundary):
        raise ValueError('Rim edge passes through the interior')
    p=q[boundary]
    r=np.roll(p,-1,axis=0)
    # Axis lengths of two half-steps or one diagonal step imply that
    # every possible crossing is an endpoint or a midpoint.
    samples=np.vstack([2*p,p+r])
    if (np.any(np.abs(r-p).sum(axis=1)!=2) or
            len(np.unique(samples,axis=0))!=len(samples) or
            (p[:,0]*r[:,1]-p[:,1]*r[:,0]).sum()!=area.sum()):
        raise ValueError('Projected boundary is not a simple grid polygon')
    return dict(boundary=len(p),triangles=len(t),areaEighths=int(-area.sum()))


def separated(front,model,pixels):
    """Linear interpolation preserves the strict depth order in the interior."""
    n=len(front.xyz)
    index=np.arange(n)
    index[:pixels]+=n
    if (len(model.xyz)!=n+pixels or not np.array_equal(model.xyz[:n],front.xyz)
            or not np.array_equal(model.xyz[n:,:2],front.xyz[:pixels,:2])
            or np.any(model.xyz[n:,2]>=front.xyz[:pixels,2])
            or not np.array_equal(model.faces[:len(front.faces)],front.faces)
            or not np.array_equal(model.faces[len(front.faces):],index[front.faces[:,[0,2,1]]])):
        raise ValueError('Wrong pairing, depth crossing or changed front')
    return float(np.min(front.xyz[:pixels,2]-model.xyz[n:,2]))


def locked(body,sensors):
    """Use precisely the GLB world coordinates, including the half-grid."""
    history=WorldLocks(None)
    fixed=np.zeros(len(body.xyz),bool)
    for name,camera,shape in sensors:
        for i in (1,2):
            c=camera if i==1 else camera.resample(2.,origin=(.5,.5))
            hit,d=on_grid(camera,body,shape,i)
            seen=hit>=0
            fixed[body.faces[np.unique(hit[seen])].ravel()]=1
            history.locks.append(Lock(name+'@'+str(i),c,d,np.zeros_like(seen)))
    return history,fixed


def relax(mask,move,locked,scale,blend):
    """Feather towards zero at protected pixels on the original sheet."""
    if not blend:
        return np.where(locked,0.,move)
    editable=np.zeros_like(mask)
    editable[mask]=~locked
    amount=np.clip((ndi.distance_transform_edt(editable)[mask]-.5)/(blend*scale),0.,1.)
    return move*amount**2*(3.-2.*amount)


def backtrack(prev,coords,history,fixed,n,mask):
    """Rasterize only changed faces against previous immutable depth buffers."""
    old=prev.xyz
    t=prev.faces[len(prev.faces)//2:]
    v=coords.copy()
    log=[]
    for step in range(10):
        moving=v[:,2]!=old[:,2]
        if moving[fixed].any():
            raise ValueError("Earlier hit moved")
        subset=t[moving[t].any(axis=1)]
        if not len(subset):
            return prev,log
        ids,j=np.unique(subset,return_inverse=True)
        j=j.reshape(-1,3).astype('i')
        bad=np.zeros(len(v),bool)
        changes={}
        for lock in history.locks:
            c=lock.camera
            h,_,z=raster_camera(c,c.project(v[ids]),j,*lock.depth.shape[::-1])
            blocked=(h>=0)&(z>=lock.depth)
            if blocked.any():
                changes[lock.name]=int(blocked.sum())
                bad[subset[h[blocked]].ravel()]=1
        log.append(changes)
        if not changes:
            return replace(prev,xyz=v),log
        neighborhood=np.ones_like(mask,bool)
        neighborhood[mask]=~bad[n:]
        gain=np.clip((ndi.distance_transform_edt(neighborhood)[mask]-.5)/(8+step*3),0.,1.)
        if step>=5:
            gain*=.55
        v[n:,2]=(old[n:,2]+(v[n:,2]-old[n:,2])*gain**2*(3.-2.*gain)).astype('f')
    raise ValueError('No verified update '+str(log[-1]))


def reconcile(prev,proposal,camera,mask,sensors,*,blend=.018,shrink=1):
    """Search along individual rear rays. Verify at triangle level afterwards."""
    if not sensors or not 0<=blend<=1 or shrink<0:
        raise ValueError('Check protected cameras and edge falloff')
    if not np.array_equal(prev.faces,proposal.faces):
        raise ValueError('Changed back connectivity')
    n=len(prev.xyz)-int(mask.sum())
    if not np.array_equal(prev.xyz[:n],proposal.xyz[:n]) or not np.array_equal(
            prev.xyz[n:,:2],proposal.xyz[n:,:2]):
        raise ValueError("A proposal changed front coordinates")
    history,fixed=locked(prev,sensors)
    old=prev.xyz[n:,2]
    dz=proposal.xyz[n:,2]-old
    mutable=np.flatnonzero(~fixed[n:]&(dz!=0.))
    if not len(mutable):
        return prev,dict(available=0,moved=0,travelMm=[0.]*4,guard=[])
    xy=np.stack(np.where(mask)[::-1],axis=1)[mutable]
    start=old[mutable]+dz[mutable]
    distance=-dz[mutable]
    shift=accumulate.seek(camera,xy,start,history,np.minimum(0.,distance),np.maximum(0.,distance),
                          stride=.002,margin=.5,shrink=shrink)
    available=np.zeros_like(old)
    available[mutable]=np.where(np.isfinite(shift),dz[mutable]+shift,0.)
    delta=relax(mask,available,fixed[n:]|(available==0.),camera.scale,blend)
    proposed=prev.xyz.copy()
    proposed[n:,2]=(old+delta).astype('f')
    changed,log=backtrack(prev,proposed,history,fixed,n,mask)
    motion=changed.xyz[n:,2]-old
    return changed,dict(available=len(mutable),moved=int(np.count_nonzero(motion)),
                         travelMm=np.percentile(np.abs(motion)*1e3,[50,90,99,100]).tolist(),guard=log)
