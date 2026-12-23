"""Fit visible planes on both sides of the inferred under-chin join."""
from dataclasses import dataclass, replace

import numpy as np

from h3_neck_fit import inputs, read, unit
from h3_front_folds import anchor_faces
from h3_refine import split
from depth.rays import face_geometry
from depth.section import outward
from depth.integration import bank, dihedral, pinned, projective, sampled, tangents, turns


def ranges(z,single,repeated):
    """Provide a small pull towards agreement only when observations are close."""
    if (single.shape!=z.shape or repeated.shape!=z.shape or z.ndim!=1 or
            not all(np.isfinite(a).all() for a in (z,single,repeated))):
        raise ValueError("Check depths on the common sample")
    delta = (single+repeated)*.5-z
    return z+.4*delta.clip(-.001,.001)*np.exp(-.5*((single-repeated)/.002)**2)


def inset_edges(points,extra,faces,edge,active,distance):
    """Keep the first new visible row within about half a native photo pixel.

    The hidden strip is deep but projects to a narrow line. Large changes of
    shading can spread into the visible face if its first row wanders with
    the old grid. Interpolate the new edges on their original planes.
    """
    u,v = faces.ravel(),np.roll(faces,-1,axis=1).ravel()
    take = active[u]|active[v]
    u,v = u[take].astype(np.int64),v[take].astype(np.int64)
    size = len(points)
    key = np.unique(np.minimum(u,v)*size+np.maximum(u,v))
    lo,hi = key//size,key%size
    if len(key)!=len(extra) or not np.array_equal(extra,(points[lo]+points[hi])*.5):
        raise ValueError("Unexpected midpoint order")
    use = edge[lo]|edge[hi]
    a = np.where(edge[lo],lo,hi)[use]
    b = np.where(edge[lo],hi,lo)[use]
    fraction = np.minimum(.5,.125/np.maximum(distance[b],.01))
    extra[use] = points[a]+fraction[:,None]*(points[b]-points[a])


def divide(camera, mesh, edge, active, original, *, distance=None):
    """Refine the visible banks. Never split the unsupported strip or the open rim."""
    if (len(mesh.xyz)!=len(edge) or edge.dtype!=bool or active.dtype!=bool or
            edge.shape!=active.shape or np.any(active&edge) or not active.any() or
            not 0<original<=len(edge)):
        raise ValueError("Check the two visible banks")
    if active[pinned.boundary(mesh.faces,len(edge))].any():
        raise ValueError("A subdivision would change the silhouette")
    # A world-space midpoint may land off the half pixel and gives the
    # intersection test near-coplanar triples after float32 export. Split
    # projected edges and interpolate affine inverse depth on the parent.
    chart = camera.project(mesh.xyz)
    chart[:,2] = projective.coordinates(camera,chart[:,2])
    points,faces = split(chart,mesh.faces,active)
    extra = points[len(mesh.xyz):]
    if distance is not None:
        inset_edges(chart,extra,mesh.faces,edge,active,distance)
    extra[:,2] /= camera.scale+camera.inverse_distance*extra[:,2]
    xyz = np.vstack((mesh.xyz,camera.unproject(extra)))
    faces = anchor_faces(faces,original,len(mesh.xyz))
    added = len(xyz)-len(edge)
    flags = np.pad(edge,(0,added))
    if not np.array_equal(faces[flags[faces].all(axis=1)],mesh.faces[edge[mesh.faces].all(axis=1)]):
        raise ValueError("Changed the inferred strip")
    return replace(mesh,xyz=xyz.astype("f").astype(float),faces=faces,
                   prior=np.pad(mesh.prior,(0,added))),flags


@dataclass
class Both:
    """Expose the same visible planes to both angular objectives."""
    measured: sampled.Constraint

    @property
    def faces(self):
        return self.measured.planes.faces

    @property
    def matrix(self):
        return self.measured.planes.matrix

    @property
    def target(self):
        return self.measured.planes.target

    @property
    def start(self):
        return self.measured.start

    @property
    def camera(self):
        return self.measured.camera

    def evaluate(self, w, full):
        return self.measured.evaluate(w,full)


def fit(camera, chart, points, faces, free, distance, valid, depths, normal, direction, inset):
    """The two sides have no shared face in this objective."""
    xy,z = chart[:,:2],chart[:,2]
    ref = z.copy()
    if not inset:
        ref[valid] = ranges(z[valid],*depths)
    near,far = (.6,1.6) if inset else (1.5,4.)
    conf = np.where(valid,1.,.02)+30.*turns.ramp(distance,far,far+1.)**4
    current = face_geometry(points,faces)[0]
    trust = 1.-turns.ramp(distance[faces].mean(axis=1),near,far)
    desired = tangents.transfer(current,direction,trust,linear=True)
    job = projective.objective(xy,faces,camera,z,ref,z,conf,desired,length=.002 if inset else .005,gain=0.)
    job.motion *= .03
    extra = sampled.constrain(job,normal,valid,gain=2. if inset else 4.)
    changes = dihedral.preserve(job,.5,floor=.075)
    joined = replace(changes,planes=Both(extra))
    block = bank.Local(joined,free,None,0.)
    return block.solve(6)


def solve(study,mesh,marks,span,method):
    inset = method=="inset"
    if inset:
        mesh,marks,_,first = solve(study,mesh,marks,span,"chin")
    elif method not in ("divided","unsplit","chin"):
        raise ValueError("Unknown chin comparison")
    v,mask = study.trial.view,study.contact
    cam = v.camera
    mean,tight,box,curve = inputs(study)
    count = int(mask.sum())
    a,b = span
    edge = np.zeros(len(mesh.xyz),bool)
    edge[a:b] = True
    if not count<=a<b<=len(edge) or (b-a)%2 or marks[edge].any():
        raise ValueError("Expected unlabelled pairs from the traced jaw")
    k = len(mesh.xyz)
    chart = cam.project(mesh.xyz)
    if method!="unsplit":
        x,y = chart[:,:2].T
        d = curve.distance(x,y)
        active = (d<(.8 if inset else 2.4))&(x>curve.start+3)&(x<curve.end-3)&~edge
        mesh,edge = divide(cam,mesh,edge,active,count,distance=d if inset else None)
        chart = cam.project(mesh.xyz)
    added = len(mesh.xyz)-k
    support = np.pad(marks,(0,added))
    distance = curve.distance(*chart[:,:2].T)
    free = distance<(2.6 if inset else 5.)
    free[pinned.boundary(mesh.faces,len(mesh.xyz))] = False
    # Include the fixed neighbours in the plane and turn terms. The hidden
    # triangles do not have a target normal or a vote in these derivatives.
    use = (distance[mesh.faces]<13.).any(axis=1)&~edge[mesh.faces].all(axis=1)
    ids,inv = np.unique(mesh.faces[use],return_inverse=True)
    faces = inv.reshape(-1,3)
    if np.any(~np.isin(np.flatnonzero(free),ids)):
        raise ValueError("Unconstrained vertex inside the strip")
    xy = chart[ids,:2]
    x,y = np.rint(xy).astype(int).T
    valid = (ids<count)&v.valid[y,x]
    depths = v.z[y[valid],x[valid]],mean[y[valid],x[valid]]
    direction = unit(read(tight,xy[faces].mean(axis=1),v.z.shape,box))
    xyz = mesh.xyz.copy()
    move = free[ids]
    out,costs = chart[ids,2],[]
    if method!="divided":
        out,costs = fit(cam,chart[ids],mesh.xyz[ids],faces,move,distance[ids],valid,
                        depths,v.normal[y,x],direction,inset)
        xyz[ids[move]] = cam.unproject(np.column_stack((xy[move],out[move]))).astype("f")
    gap = (xyz[a:b:2,2]-xyz[a+1:b:2,2])*1000.
    if not (gap>0.).all() or not outward(cam.project(xyz),mesh.faces).all():
        raise ValueError("Reversed fold or projected triangle")
    change = np.abs(out-chart[ids,2])*1000.
    intended = np.zeros_like(v.z)
    intended[mask] = xyz[:count,2]
    note = dict(method=method,costs=costs,added=added,edited=int(np.any(xyz!=mesh.xyz,axis=1).sum()),
                free=int(free.sum()),gapMm=np.percentile(gap,[0,50,100]).round(6).tolist(),
                movementMm=np.percentile(change[move],[50,95,100]).round(6).tolist(),
                measuredMm=np.percentile(change[move&valid],[50,95,100]).round(6).tolist())
    if inset:
        note.update(added=first["added"]+added,inner=added,first=first)
    return replace(mesh,xyz=xyz),support,intended,note
