"""Reconcile steep triangles with the 3D contour of the two open arm gaps."""
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from h3 import SIZE
from h3_grazing_fit import pigment, windows, registered, repeated_depth
from h3_front_observe import angle
from h3_perimeter_fit import exterior, read, unit, protect, outline, Both
from depth.rays import face_geometry
from depth.section import outward
from depth.integration import bank, contour, dihedral, pinned, projective, sampled


@dataclass
class Region:
    vertices: np.ndarray
    tri: np.ndarray
    chart: np.ndarray
    active: np.ndarray
    outer: np.ndarray
    observed: np.ndarray
    distance: np.ndarray
    chain: np.ndarray
    first: np.ndarray
    mean: np.ndarray
    normals: np.ndarray
    raw: np.ndarray
    stable: np.ndarray
    current: np.ndarray


def region(study,mesh,marks):
    v,mask = study.trial.view,study.contact
    cam = v.camera
    chart = registered(cam,mesh.xyz,mask)
    count = int(mask.sum())
    ring = pinned.boundary(mesh.faces,len(chart))
    outer = exterior(mask,ring,len(chart))
    selected = windows(mask.shape,study.photo.joints).any(axis=0)
    selected &= ndimage.distance_transform_edt(~pigment(study.photo.rgb))>14.
    x,y = np.rint(chart[:,:2]).astype(int).T
    active = selected[y,x]
    if np.any(active[ring]&~outer[ring]) or marks[active&outer].any():
        raise ValueError("A marked sample or a separate bank reaches an opening")
    # Include the fixed neighbours of every incident triangle for the
    # signed turn and the two ends of each boundary chain.
    touch = np.zeros(len(chart),bool)
    touch[mesh.faces[active[mesh.faces].any(axis=1)]] = True
    ids,index = np.unique(mesh.faces[touch[mesh.faces].any(axis=1)],return_inverse=True)
    tri = index.reshape(-1,3)
    p = chart[ids]
    a,b = x[ids],y[ids]
    observed = (ids<count)&v.valid[b,a]
    chain = contour.triples(tri,outer[ids],active[ids])
    centres = p[tri,:2].mean(axis=1)
    solver = study.solver
    q = read(solver.data["normal1024"],centres,mask.shape)
    raw = unit(q)
    dx,dy = ((centres-cam.center)*cam.inverse_distance/cam.scale).T
    forward = raw[:,2]-dx*raw[:,0]+dy*raw[:,1]
    stable = np.isfinite(raw).all(axis=1)&(np.linalg.norm(q,axis=1)>.9)&(forward>.01)
    if not stable.any():
        raise ValueError("Missing predicted directions over the arm openings")
    return Region(ids,tri,p,active[ids],outer[ids],observed,
                  ndimage.distance_transform_edt(mask)[b,a],chain,v.z[b,a],
                  repeated_depth(solver,v)[b,a],v.normal[b,a],
                  raw,stable,
                  face_geometry(mesh.xyz[ids],tri)[0]@cam.R.T)


# Outline weight, range pressure and whether to release matched depths.
METHODS = {"rimfree":(0.,0.,False), "rimtight":(6.,0.,False),
           "rimdepth":(.25,12.,True), "rimforce":(.25,12.,False),
           "opening":(.25,2.,False)}


def targets(z,first,mean,observed):
    """Point to the closest end of the range where both want the same change."""
    if (observed.dtype!=bool or z.ndim!=1 or z.shape!=observed.shape or
            first.shape!=z.shape or mean.shape!=z.shape or not np.isfinite(z).all() or
            not np.isfinite(first[observed]).all() or not np.isfinite(mean[observed]).all()):
        raise ValueError("Check heights and supported range")
    a,b = np.where(observed,first,z),np.where(observed,mean,z)
    nearest = np.clip(z,np.minimum(a,b),np.maximum(a,b))
    locked = observed&(np.minimum(abs(a-z),abs(b-z))<=.001)
    return nearest,locked


def movable(p,all_depths):
    steep = p.stable&(p.raw[:,2]<.55)
    active = np.zeros(len(p.vertices),bool)
    active[p.tri[steep]] = True
    closest,locked = targets(p.chart[:,2],p.first,p.mean,p.observed)
    free = active&p.active
    if not all_depths:
        free &= ~locked
    return free,closest


def solve(study,mesh,marks,p,method):
    v,mask = study.trial.view,study.contact
    cam = v.camera
    bend,pressure,all_depths = METHODS[method]
    ids,tri,xy,z = p.vertices,p.tri,p.chart[:,:2],p.chart[:,2]
    free,nearest = movable(p,all_depths)
    target = np.where(p.stable[:,None],p.raw,p.current)
    error = angle(p.current,target)
    # When both depths disagree by over 6 mm AND a neighbouring facet
    # disagrees by over 15 degrees, give range more influence locally.
    worst = np.zeros(len(ids))
    np.maximum.at(worst,tri.ravel(),np.repeat(error,3))
    amount = np.clip((abs(nearest-z)-.006)/.004,0.,1.)
    drive = pressure*amount**2*np.clip((worst-15.)/15.,0.,1.)
    weight = np.where(p.observed,1.,.25)+drive
    prior = np.where(p.observed,.75*z+.25*p.mean,z)
    prior = (prior+drive*(.2*z+.8*nearest))/(1.+drive)
    planes = projective.objective(xy,tri,cam,z,prior,nearest,weight,target,length=.010,gain=8.)
    planes.motion *= .01
    planes.area *= np.minimum(1.,5./np.maximum(error,.1))
    measured = sampled.constrain(planes,p.normals,p.observed,gain=6. if method=="opening" else 1.)
    changes = dihedral.preserve(planes,24.,floor=2.4)
    skirt = p.distance[tri].min(axis=1)<=4.
    changes.weight[skirt[changes.pairs].any(axis=1)] *= 3.
    if method=="opening":
        # A small area or a weak local reading must not remove all
        # resistance to a fold absent from the source directions.
        changes.weight = np.maximum(.5,changes.weight)
    task = contour.constrain(replace(changes,planes=Both(measured)),xy,p.chain,
                             gain=bend,tolerance=.1)
    heights,costs = bank.Local(task,free,None,0.).solve(10)
    points = mesh.xyz[ids]
    proposed = points.copy()
    proposed[free] = cam.unproject(np.column_stack((xy[free],heights[free]))).astype("f")
    native = cam.resample(SIZE[0]/mask.shape[1])
    q = native.project(points)[:,:2]
    box = (*np.floor(q.min(axis=0)-3).astype(int),*np.ceil(q.max(axis=0)+3).astype(int))
    fixed = protect(points,proposed,tri,p.outer,lambda t:outline(native,box,tri,t))
    xyz = mesh.xyz.copy()
    xyz[ids[free]] = fixed[free]
    moved = np.any(xyz[ids]!=points,axis=1)
    if ((moved&~free).any() or marks[ids[moved&p.outer]].any() or
            not outward(cam.project(xyz),mesh.faces).all()):
        raise ValueError("Changed a locked sample or inverted an arm triangle")
    intended = np.zeros_like(v.z)
    intended[mask] = xyz[:int(mask.sum()),2]
    return replace(mesh,xyz=xyz),marks,intended,dict(method=method,costs=costs,
         available=int(free.sum()),moved=int(moved.sum()),edge=int((moved&p.outer).sum()),
         pinned=int(np.any(proposed!=fixed,axis=1).sum()),drive=int(((drive>0.)&free).sum()))
