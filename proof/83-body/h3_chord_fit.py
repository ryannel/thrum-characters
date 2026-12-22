"""One-camera trial for abrupt turns confined to a colour transition."""
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from h3_colour import pigment
from h3_cover_review import regions, chords as readings
from h3_metrics import boundary_indices
from h3_fan_fit import registered
from h3_range_balance import repeated_depth
from depth.rays import face_geometry
from depth.integration import chords, pinned, projective


def ramp(x):
    a = np.clip(x,0.,1.)
    return a*a*(3.-2.*a)


@dataclass
class Evidence:
    direction: np.ndarray
    weight: np.ndarray
    centres: np.ndarray
    crossings: dict
    checks: dict


def inspect(study):
    """Use only the original camera, colour and observed map values."""
    v = study.trial.view
    valid = v.valid&study.contact
    cam = v.camera
    mean = repeated_depth(study.solver,v)
    blue = pigment(study.photo.rgb)
    if blue.shape!=valid.shape:
        raise ValueError("Unregistered colour")
    parts = regions(blue)
    estimates,allowed = zip(*(chords.secants(cam,field,valid,k)
                               for field,k in ((mean,4),(mean,2),(v.z,4))))
    delta,common = chords.unsupported(v.normal,estimates,np.logical_and.reduce(allowed))
    weight = np.zeros_like(v.z,dtype=float)
    centres = np.zeros(valid.shape+(2,),float)
    log = {}
    dist = ndimage.distance_transform_edt(valid)
    safe = ndimage.minimum_filter(allowed[0],3,mode="constant")
    for name in ("Left","Right"):
        mark = parts[name]
        y,x,_,_ = boundary_indices(blue,valid,mark)
        reach,log[name] = chords.selection(delta,common,mark,(x,y))
        if not log[name]["active"]:
            continue
        # The lower piece touches a real fold. Limit this trial to separate
        # upper components with measured clearance around the tested edge.
        cy,cx = ndimage.center_of_mass(mark)
        use = ramp((10.-reach)/5.5)*ramp((dist-5.)/6.)*ramp((v.normal[:,:,2]-.16)/.23)
        use *= safe&(ndimage.distance_transform_edt(~mark)<10.)
        if (use[~allowed[0]]>0.).any() or ((use>0)&(weight>0)).any():
            raise ValueError("Incomplete or overlapping direction change")
        weight += use
        centres[use>0] = (cx,cy)
    checks = {}
    for key,n in (("normal",v.normal),("original",estimates[2]),("mean",estimates[0]),
                  ("short",estimates[1])):
        out = readings(n,mean,blue,valid,parts=parts)
        checks[key] = {k:r["turn"] for k,r in out.items()}
    return Evidence(estimates[0],weight,centres,log,checks)


def solve(study, mesh, marks, signal, method):
    v = study.trial.view
    mask,cam = study.contact,v.camera
    if method not in ("radial","chord","partial"):
        raise ValueError("Unknown rim trial")
    chart = registered(cam,mesh.xyz,mask)
    count = int(mask.sum())
    active = np.zeros(len(chart),bool)
    active[:count] = signal.weight[mask]>0.
    active[pinned.boundary(mesh.faces,len(chart))] = False
    if not active.any():
        raise ValueError("No substantial disagreement at a tested edge")
    local = mesh.faces[active[mesh.faces].any(axis=1)]
    ids,inverse = np.unique(local,return_inverse=True)
    if ids.max()>=count:
        raise ValueError("Do not cross a local detail or contact cut")
    tri = inverse.reshape(-1,3)
    p = chart[ids,:2]
    x,y = np.rint(p).astype(int).T
    orig = face_geometry(mesh.xyz[ids],tri)[0] @ cam.R.T
    weights = signal.weight[y,x][tri]
    w = weights.mean(axis=1)
    desired = chords.unit(signal.direction[y,x][tri].mean(axis=1))
    if method!="chord":
        locations = signal.centres[y,x][tri]
        centre = np.sum(weights[:,:,None]*locations,axis=1)/weights.sum(axis=1,keepdims=True)
        desired = chords.radial(orig,desired,p[tri].mean(axis=1)-centre)
    if method=="partial":
        w *= .75
    target = chords.unit(orig+w[:,None]*(desired-orig))
    z = chart[ids,2]
    planes = projective.objective(p,tri,cam,z,z,z,np.ones(len(ids)),target,length=.010,gain=0.)
    free = active[ids]
    result,trace = pinned.solve(planes,free,passes=4)
    xyz = mesh.xyz.copy()
    xyz[ids[free]] = cam.unproject(np.column_stack([p[free],result[free]])).astype("f")
    if not np.array_equal(xyz[~active],mesh.xyz[~active]):
        raise ValueError("Moved observed geometry outside the trial")
    intended = np.zeros_like(v.z)
    intended[mask] = xyz[:count,2]
    moved = np.any(xyz!=mesh.xyz,axis=1)
    dist = np.abs(result[free]-z[free])*1000
    return replace(mesh,xyz=xyz),marks,intended,dict(method=method,costs=trace,
        selected=int(active.sum()),changed=int(moved.sum()),crossings=signal.crossings,
        shiftMm=np.percentile(dist,[50,95,100]).round(6).tolist())
