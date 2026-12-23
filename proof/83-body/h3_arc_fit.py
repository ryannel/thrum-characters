"""An alternative target only along supported arcs of the upper colour edges."""
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from h3_chord_fit import pigment, regions, registered, repeated_depth
from depth.rays import face_geometry
from depth.integration import arcs, chords, pinned, projective, sampled
from depth.section import outward


# Screen length in metres, strength of the original direction constraint, radial only.
METHODS = {"capped":(.020,1.,True), "shortarc":(.005,0.,True),
           "twoway":(.020,0.,False), "arcs":(.020,0.,True)}


@dataclass
class Signal:
    weight: np.ndarray
    centre: np.ndarray
    valid: np.ndarray
    estimates: tuple
    parts: dict
    crossings: dict


def inspect(study):
    v = study.trial.view
    valid = v.valid&study.contact
    parts = regions(pigment(study.photo.rgb))
    mean = repeated_depth(study.solver,v)
    estimates,masks = zip(*(chords.secants(v.camera,a,valid,k)
                             for a,k in ((mean,4),(v.z,4),(mean,2))))
    ok = np.logical_and.reduce(masks)
    selected,origins = np.zeros_like(v.z,dtype=float),np.zeros(valid.shape+(2,))
    checks = {}
    for key in ("Left","Right"):
        mark = parts[key]
        weight,checks[key] = arcs.confidence(mark,ok,v.normal,estimates)
        change = weight>0.
        if (change&((selected>0.)|~ok|parts["Lower"]|parts["Waist"])).any():
            raise ValueError("Check overlap of colour edges and depth support")
        origins[change] = ndimage.center_of_mass(mark)[::-1]
        selected += weight
    return Signal(selected,origins,ok,estimates,parts,checks)


def solve(study,mesh,marks,signal,method):
    v,mask = study.trial.view,study.contact
    cam = v.camera
    length,guard,across = METHODS[method]
    chart = registered(cam,mesh.xyz,mask)
    count = int(mask.sum())
    active = np.zeros(len(chart),bool)
    active[:count] = signal.weight[mask]>0.
    if not active.any() or active[pinned.boundary(mesh.faces,len(chart))].any():
        raise ValueError("Expected complete interior strips")
    local = mesh.faces[active[mesh.faces].any(axis=1)]
    ids,t = np.unique(local,return_inverse=True)
    if ids.max()>=count:
        raise ValueError("Unexpected overlap with local detail or contact cuts")
    tri = t.reshape(-1,3)
    p,z = chart[ids,:2],chart[ids,2]
    x,y = np.rint(p).astype(int).T
    if not signal.valid[y,x].all():
        raise ValueError("An incident plane lacks a depth chord")
    original = face_geometry(mesh.xyz,local)[0]@cam.R.T
    weights = signal.weight[y,x][tri]
    goal = chords.unit(signal.estimates[0][y,x][tri].mean(axis=1))
    if across:
        offsets = signal.centre[y,x][tri]
        centre = np.sum(weights[:,:,None]*offsets,axis=1)/weights.sum(axis=1,keepdims=True)
        goal = chords.radial(original,goal,p[tri].mean(axis=1)-centre)
    direction = chords.unit(original+weights.mean(axis=1,keepdims=True)*(goal-original))
    job = projective.objective(p,tri,cam,z,z,z,np.ones_like(z),direction,length=length,gain=0.)
    if guard:
        job = sampled.constrain(job,v.normal[y,x],v.valid[y,x],gain=guard)
    free = active[ids]
    out,trace = pinned.solve(job,free,passes=4)
    xyz = mesh.xyz.copy()
    xyz[active] = cam.unproject(np.column_stack([p[free],out[free]])).astype("f")
    if not outward(cam.project(xyz),local).all():
        raise ValueError("Folded at the colour edge")
    intended = np.zeros_like(v.z)
    intended[mask] = xyz[:count,2]
    shift = abs(xyz[active,2]-mesh.xyz[active,2])*1000
    return replace(mesh,xyz=xyz),marks,intended,dict(method=method,costs=trace,
        selected=int(active.sum()),changed=int(np.any(xyz!=mesh.xyz,axis=1).sum()),
        shiftMm=np.percentile(shift,[50,95,100]).round(6).tolist(),crossings=signal.crossings)
