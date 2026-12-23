"""Fit the unsupported crown and a narrow collar without moving good depth samples."""
from dataclasses import dataclass, replace

import numpy as np

from h3 import SIZE
from h3_grazing_fit import registered, repeated_depth
from h3_perimeter_fit import exterior, read, unit, protect, outline, Both
from depth.rays import face_geometry
from depth.section import outward
from depth.integration import bank, contour, dihedral, pinned, projective, rim, sampled


@dataclass
class Region:
    vertices: np.ndarray
    tri: np.ndarray
    chart: np.ndarray
    active: np.ndarray
    outer: np.ndarray
    observed: np.ndarray
    edge: np.ndarray
    chain: np.ndarray
    first: np.ndarray
    mean: np.ndarray
    normals: np.ndarray
    raw: np.ndarray
    crop: np.ndarray


def grow(tri,mask):
    result = np.zeros_like(mask)
    result[tri[mask[tri].any(axis=1)]] = True
    return result


def region(study,mesh,marks):
    v,mask = study.trial.view,study.contact
    cam = v.camera
    chart = registered(cam,mesh.xyz,mask)
    count = int(mask.sum())
    ring = pinned.boundary(mesh.faces,len(chart))
    outer = exterior(mask,ring,len(chart))
    edge = outer&(chart[:,1]<study.photo.joints[1:3,1].mean())
    # Three rings above the eyes. Retain two more for derivatives across
    # every shared edge, including the seam with fixed vertices.
    active = grow(mesh.faces,grow(mesh.faces,grow(mesh.faces,edge)))
    if np.any(marks[active&outer]) or np.any(active[ring]&~outer[ring]):
        raise ValueError("A separate bank or support point reaches the open crown")
    touch = grow(mesh.faces,active)
    ids,index = np.unique(mesh.faces[touch[mesh.faces].any(axis=1)],return_inverse=True)
    tri = index.reshape(-1,3)
    p = chart[ids]
    a,b = np.rint(p[:,:2]).astype(int).T
    observed = (ids<count)&v.valid[b,a]
    chain = contour.triples(tri,outer[ids],edge[ids])
    centres = p[tri,:2].mean(axis=1)
    solver = study.solver
    field,_,box = study.fields["head"]
    q = read(solver.data["normal1024"],centres,mask.shape)
    r = read(field,centres,mask.shape,box)
    if (not np.isfinite([q,r]).all() or np.min(np.linalg.norm(q,axis=1))<.75 or
            np.min(np.linalg.norm(r,axis=1))<.9 or len(chain)!=int(edge.sum())):
        raise ValueError("Missing or incomplete crown observations")
    return Region(ids,tri,p,active[ids],outer[ids],observed,edge[ids],chain,
                  v.z[b,a],repeated_depth(solver,v)[b,a],v.normal[b,a],unit(q),unit(r))


# Tangent gain and penalty on inverse depth departures at spans 1 and 3.
METHODS = {"capplanes":(0.,0.),"captaut":(.8,.6),"capturn":(.14,0.),"scalp":(.14,.08)}


def movable(p):
    z = p.chart[:,2]
    near = np.minimum(abs(p.first-z),abs(p.mean-z))<=.001
    disputed = abs(p.first-p.mean)>=.008
    return p.active&(~p.observed|~(near|disputed))


def solve(study,mesh,marks,p,method):
    v,mask = study.trial.view,study.contact
    cam = v.camera
    bend,height = METHODS[method]
    ids,tri,xy,z = p.vertices,p.tri,p.chart[:,:2],p.chart[:,2]
    free = movable(p)
    target = unit(.5*(p.raw+p.crop))
    u,w = ((xy[tri].mean(axis=1)-cam.center)*cam.inverse_distance/cam.scale).T
    if not np.all(target[:,2]-u*target[:,0]+w*target[:,1]>.01):
        raise ValueError("A proposed crown direction points through the surface")
    area = projective.coefficients(xy,tri,cam)[1]
    weight = pinned.area_weighted(tri,area,len(ids))+2.*p.observed
    planes = projective.objective(xy,tri,cam,z,z,z,weight,target,length=.008,gain=0.)
    planes.motion *= .01
    planes.area = np.maximum(planes.area,.18)
    measured = sampled.constrain(planes,p.normals,p.observed,gain=5.)
    changes = dihedral.preserve(planes,5.,floor=1.)
    task = replace(changes,planes=Both(measured))
    if bend:
        curve = contour.constrain(task,xy,p.chain,gain=1.,tolerance=.1)
        # A visible kink in projection cannot be removed along a camera ray.
        # Downweight the tangent constraint at these corners.
        task = replace(curve,weight=bend*curve.weight**6)
    if height:
        task = rim.guard(task,xy,p.chain,spans=(1,3),gain=height,tolerance=.45)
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
        raise ValueError("Changed a locked sample or inverted a crown triangle")
    intended = np.zeros_like(v.z)
    intended[mask] = xyz[:int(mask.sum()),2]
    return replace(mesh,xyz=xyz),marks,intended,dict(method=method,costs=costs,
         available=int(free.sum()),moved=int(moved.sum()),edge=int((moved&p.outer).sum()),
         pinned=int(np.any(proposed!=fixed,axis=1).sum()),measured=int((moved&p.observed).sum()))
