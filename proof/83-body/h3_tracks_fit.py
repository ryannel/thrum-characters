"""Rebuild heights from one cue at a time, keeping the projected front fixed."""
from dataclasses import replace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from h3_fan_fit import registered, SIZE
from h3_balance_review import repeated_depth
from depth.integration import bends, independent, ray_height
from depth.section import outward

RANGE = ("onereading","rangeonly")
PLANES = ("directiononly","tightonly")


def layout(camera,mesh,mask):
    """Reuse the camera rays and open cuts, never the existing height solution.

    Adjacent banks at a contact project on top of each other. A single
    depth reading would put both at the same XYZ. Leave a numerical slot
    just wide enough to survive a float32 export, on *all* four controls.
    """
    chart = registered(camera,mesh.xyz,mask)
    count = int(mask.sum())
    xy = chart[:,:2].copy()
    xy[:count] = np.rint(xy[:count])
    # Very small triangles near a pixel centre can underflow the existing
    # area test at shallow depths. Move only the extra subpixel vertices.
    distance = xy-np.rint(xy)
    radius = np.max(abs(distance),axis=1)
    amount = np.minimum(.8*radius,.5*np.maximum(0.,.016-radius))
    xy += distance*np.divide(amount,radius,out=np.zeros_like(radius),where=radius>0)[:,None]

    f = mesh.faces.astype(np.int64)
    a,b = np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])).T
    _,inv,n = np.unique(np.minimum(a,b)*len(xy)+np.maximum(a,b),return_counts=True,return_inverse=True)
    if n.max()>2:
        raise ValueError("Nonmanifold input")
    a,b = a[n[inv]==1],b[n[inv]==1]
    rim = np.unique(np.r_[a,b])
    pairs = rim[cKDTree(xy[rim]).query_pairs(.001,output_type="ndarray")]
    ids = np.unique(pairs)
    if not len(ids) or len(ids)!=pairs.size or ids.min()<count:
        raise ValueError("Check both sides of the finger cuts")
    inward = np.column_stack(((xy[b]-xy[a])[:,1],-(xy[b]-xy[a])[:,0]))
    inward /= np.linalg.norm(inward,axis=1)[:,None]
    normal = np.zeros_like(xy)
    for vertex in (a,b):
        np.add.at(normal,vertex,inward)
    xy[ids] += .001*normal[ids]/np.linalg.norm(normal[ids],axis=1)[:,None]
    if not np.isfinite(xy).all() or not outward(xy,mesh.faces).all():
        raise ValueError("Invalid projected chart")
    # Keep a copy of the old ordering solely to score each result afterwards.
    order = np.sign(np.diff(chart[pairs,2],axis=1).ravel())
    return xy,pairs,order,dict(slot=.001,moved=int((amount>0.).sum()),
                              maxShift=float(np.max(abs(xy-chart[:,:2]))))


def directions(view,centres,fields):
    """One unit sample per triangle, with optional registered close-ups."""
    unit = bends.relief.unit
    ans = unit(bends.sample(view.normal.astype("f"),centres).astype(float))
    incomplete = np.linalg.norm(ans,axis=1)<.9
    if incomplete.any():
        ids = ndimage.distance_transform_edt(~view.valid,return_indices=True,return_distances=False)
        ans[incomplete] = unit(bends.sample(view.normal[tuple(ids)],centres[incomplete]).astype(float))
    detail = {}
    if fields:
        photo = (centres+.5)*np.array(SIZE)/view.z.shape[::-1]-.5
        for name,(field,_,box) in fields.items():
            lo,hi = np.array(box).reshape(-1,2)
            here = ((photo>=lo)&(photo<hi)).all(axis=1)
            shape = np.array(field.shape[:2][::-1])
            pos = (photo[here]-lo+.5)*shape/(hi-lo)-.5
            q = unit(bends.sample(field,pos).astype(float))
            inside = np.minimum(pos,shape-pos-1.).min(1)
            weight = np.clip(inside/32.,0,1)*np.clip((q[:,2]+.16)/.21,0.,1.)
            ans[here] = unit(ans[here]+weight[:,None]*(q-ans[here]))
            detail[name] = dict(full=int((weight==1).sum()),mixed=int(((weight>0)&(weight<1)).sum()))
    return ans,dict(extended=int(incomplete.sum()),windows=detail)


def solve(study,mesh,marks,method,plan):
    view,mask = study.trial.view,study.contact
    cam = view.camera
    count = int(mask.sum())
    xy,pairs,order,position = plan
    if method in RANGE:
        field = view.z if method=="onereading" else repeated_depth(study.solver,view)
        z = independent.depth_only(xy,field,mask&view.valid)
        notes = dict(nearest=int((mask&~view.valid).sum()))
    elif method in PLANES:
        fields = study.fields if method=="tightonly" else {}
        origin = np.zeros(len(xy),bool)
        origin[:count] = view.valid[mask]
        n,source = directions(view,xy[mesh.faces].mean(axis=1),fields)
        z,stats = independent.normal_only(cam,xy,mesh.faces,n,origin)
        notes = dict(stats,**source)
    else:
        raise ValueError("Unknown observation")
    xyz = cam.unproject(np.column_stack([xy,z])).astype("f").astype(float)
    target = np.zeros_like(view.z)
    target[mask] = xyz[:count,2]
    gap = np.diff(xyz[pairs,2],axis=1).ravel()*order*1000.
    note = dict(method=method,source=notes,chart=position,pairs=len(pairs),
                gapMm=np.percentile(gap,[0,50,100]).round(6).tolist(),
                small=int((abs(gap)<.1).sum()),reversed=int((gap<0.).sum()))
    return replace(mesh,xyz=xyz),marks,target,note
