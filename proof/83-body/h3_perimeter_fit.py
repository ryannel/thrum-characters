"""Reconcile the unsupported hand outline with the registered local directions."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from h3_chin_fit import Both
from h3_edge_detail import read, unit
from h3 import SIZE
from depth.rays import face_geometry, raster
from depth.section import outward
from depth.integration import dihedral, pinned, projective, sampled

# Free the neighbour, compare signed changes, add extra height resistance.
METHODS = {"border":(False,4.,0.),"direct":(True,0.,0.),
           "resist":(True,6.,.5),"perimeter":(True,4.,0.)}


@dataclass
class Hand:
    name: str
    ids: np.ndarray
    tri: np.ndarray
    chart: np.ndarray
    edge: np.ndarray
    allowed: np.ndarray
    measured: np.ndarray
    box: tuple


def exterior(mask,ring,size):
    """The first added block owns axial silhouette crossings. Exclude all cuts."""
    if (mask.ndim!=2 or mask.dtype!=bool or not mask.any() or mask.all() or
            ring.ndim!=1 or ring.dtype.kind not in "iu" or not len(ring) or
            ring.min()<0 or ring.max()>=size or np.any(ring[1:]<=ring[:-1])):
        raise ValueError("Check chart and ordered open edges")
    start = int(mask.sum())
    length = int(np.sum(mask[1:]!=mask[:-1])+np.sum(mask[:,1:]!=mask[:,:-1]))
    end = start+length
    outer = np.zeros(size,bool)
    outer[start:end] = True
    if end>size or int(outer[ring].sum())!=length:
        raise ValueError("Missing exterior edges")
    return outer


def region(study,mesh,marks):
    v,mask = study.trial.view,study.contact
    chart = v.camera.project(mesh.xyz)
    n = len(chart)
    faces = mesh.faces
    ring = pinned.boundary(faces,n)
    outer = exterior(mask,ring,n)
    other = ring[~outer[ring]]
    if np.any(marks[outer]) or not len(other):
        raise ValueError("Expected unsupported outer crossings and separate finger banks")
    seen = np.zeros(n,bool)
    count = int(mask.sum())
    seen[:count] = v.valid[mask]
    inside = (np.arange(n)<count)&~seen&~marks.astype(bool)
    inside[ring] = False
    cuts = cKDTree(chart[other,:2])
    claimed = np.zeros(n,bool)
    result = []
    for name in ("hand0","hand1"):
        field,_,box = study.fields[name]
        a,b,c,d = box
        h,w = field.shape[:2]
        nx,ny = ((chart[:,:2]+.5)*(SIZE[0]/v.z.shape[1])).T
        x,y = (nx-a)*w/(c-a)-.5,(ny-b)*h/(d-b)-.5
        use = (x>28)&(y>28)&(x<w-28)&(y<h-28)
        use[use] = cuts.query(chart[use,:2])[0]>8.
        edge = use&outer
        allow = np.zeros(n,bool)
        allow[faces[edge[faces].any(axis=1)].ravel()] = True
        allow = edge|(allow&inside&use)
        if not edge.any() or np.any(allow&(claimed|seen|marks.astype(bool))):
            raise ValueError("Check allowed hand regions")
        claimed |= allow
        # Include the fixed neighbours of every incident triangle for the
        # change-of-direction term, even when only the outer edge is free.
        touch = np.zeros(n,bool)
        touch[faces[allow[faces].any(axis=1)].ravel()] = True
        ids,t = np.unique(faces[touch[faces].any(axis=1)],return_inverse=True)
        result.append(Hand(name,ids,t.reshape(-1,3),chart[ids],edge[ids],allow[ids],seen[ids],box))
    return result


def outline(camera,box,faces,points):
    """Round once in native screen coordinates, matching the full export test."""
    a,b,c,d = box
    vertices = camera.project(points).astype("f")
    vertices[:,:2] -= [a,b]
    return raster(vertices,faces,c-a,d-b)[0]


def protect(original,proposed,faces,edge,hit):
    """Float32 can move an edge across a pixel centre. Pin that edge and recheck."""
    first = hit(original)
    proposed = proposed.copy()
    for _ in range(8):
        now = hit(proposed)
        changed = (now>=0)!=(first>=0)
        if not changed.any():
            return proposed
        ids = np.where(first[changed]>=0,first[changed],now[changed])
        verts = np.unique(faces[ids])
        fix = verts[edge[verts]&np.any(proposed[verts]!=original[verts],axis=1)]
        if not len(fix):
            break
        proposed[fix] = original[fix]
    raise ValueError("Could not retain all silhouette samples")


def solve(study,mesh,marks,hands,method):
    v,mask = study.trial.view,study.contact
    cam = v.camera
    native = cam.resample(SIZE[0]/mask.shape[1])
    extend,turn,anchor = METHODS[method]
    xyz = mesh.xyz.copy()
    details = {}
    for hand in hands:
        ids,tri,chart = hand.ids,hand.tri,hand.chart
        p,z = chart[:,:2],chart[:,2]
        points = mesh.xyz[ids]
        x,y = np.rint(p).astype(int).T
        move = hand.allowed if extend else hand.edge
        field = study.fields[hand.name][0]
        goal = read(field,p[tri].mean(axis=1),mask.shape,hand.box)
        valid = np.linalg.norm(goal,axis=1)>.75
        target = unit(goal).astype(float)
        target[~valid] = face_geometry(points,tri[~valid])[0]@cam.R.T
        area = projective.coefficients(p,tri,cam)[1]
        support = pinned.area_weighted(tri,area,len(ids))+anchor*move
        planes = projective.objective(p,tri,cam,z,z,z,support,target,length=.002,gain=0.)
        guard = sampled.constrain(planes,v.normal[y,x],hand.measured,gain=1. if anchor else 0.)
        job = guard
        if turn:
            changes = dihedral.preserve(planes,turn,floor=.2*turn)
            if anchor:
                changes.weight = np.maximum(changes.weight,.04*turn)
            job = replace(changes,planes=Both(guard))
        out,costs = pinned.solve(job,move,passes=6)
        positions = points.copy()
        positions[move] = cam.unproject(np.column_stack((p[move],out[move]))).astype("f")
        protected = protect(points,positions,tri,hand.edge,lambda q:outline(native,hand.box,tri,q))
        xyz[ids[move]] = protected[move]
        delta = np.abs(points[:,2]-protected[:,2])*1000.
        details[hand.name] = dict(costs=costs,available=int(move.sum()),
            pinned=int(np.any(positions!=protected,axis=1).sum()),
            movementMm=np.percentile(delta[move],[50,95,100]).round(6).tolist())
    moved = np.any(mesh.xyz!=xyz,axis=1)
    if (marks[moved].any() or moved[:int(mask.sum())][v.valid[mask]].any() or
            not outward(cam.project(xyz),mesh.faces).all()):
        raise ValueError("Changed a measured point or inverted a triangle")
    intended = np.zeros_like(v.z)
    intended[mask] = xyz[:int(mask.sum()),2]
    return replace(mesh,xyz=xyz),marks,intended,dict(method=method,hands=details,edited=int(moved.sum()))
