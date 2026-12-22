"""Fit steep, measured portions of both underarms without closing the gaps."""
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from h3_colour import pigment
from h3_front_resolution import resize
from h3_front_observe import unit as normalize

from h3_fan_fit import registered
from h3_range_balance import repeated_depth
from depth.rays import face_geometry
from depth.integration import dihedral, pinned, projective


def windows(shape,joints):
    """Fixed rectangles below the shoulder joints, in units of shoulder span."""
    centres = joints[5:7,:2]
    if centres.shape!=(2,2) or not np.isfinite(centres).all():
        raise ValueError("Check shoulder positions")
    step = abs(centres[1,0]-centres[0,0])
    if not 16.<step<shape[1]:
        raise ValueError("Check shoulder span")
    y,x = np.ogrid[:shape[0],:shape[1]]
    regions = []
    for u,v in centres[np.argsort(centres[:,0])]:
        regions.append((np.abs(x-u)<step/8.)&(y>v+.12*step)&(y<v+.44*step))
    return np.stack(regions)


@dataclass
class Patch:
    chart: np.ndarray
    active: np.ndarray
    vertices: np.ndarray
    triangles: np.ndarray
    index: np.ndarray
    measured: np.ndarray
    paired: np.ndarray
    original: np.ndarray
    current: np.ndarray
    target: np.ndarray


def unit(x):
    norm = np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm<1.e-7):
        raise ValueError("Missing or opposing directions")
    return x/norm


def available(cam,mask,valid,original,raw):
    """Retain measured normals independently inside the silhouette.

    The axial height sampler needs a stable front-facing slope. The normal
    objective never divides by that cosine. Test actual camera visibility
    before using a direction omitted by the original joint depth mask.
    """
    if (valid.shape!=mask.shape or valid.dtype!=bool or mask.dtype!=bool or
            original.shape!=mask.shape+(3,) or raw.shape!=original.shape):
        raise ValueError("Check projected fields")
    y,x = np.ogrid[:len(mask),:mask.shape[1]]
    shift = (x-cam.center[0])*raw[:,:,0]-(y-cam.center[1])*raw[:,:,1]
    forward = raw[:,:,2]-cam.inverse_distance*shift/cam.scale
    inside = (ndimage.distance_transform_edt(mask)>3.)&(forward>.01)
    use = inside&np.isfinite(raw).all(axis=2)&(np.linalg.norm(raw,axis=2)>.99)
    return mask&(valid|use),np.where(use[:,:,None],raw,original)


def patch(study,mesh):
    v,mask = study.trial.view,study.contact
    cam = v.camera
    chart = registered(cam,mesh.xyz,mask)
    count = int(mask.sum())
    raw = normalize(resize(study.solver.standard.normal,mask.shape))
    usable,directions = available(cam,mask,v.valid,v.normal,raw)
    # The outer flank samples of the separate colour test reach ten steps.
    clear = ndimage.distance_transform_edt(~pigment(study.photo.rgb))>14.
    selected = windows(mask.shape,study.photo.joints)&clear&usable&(directions[:,:,2]<.55)
    if not selected.any(axis=(1,2)).all():
        raise ValueError("Missing steep underarm readings")
    active = np.zeros(len(chart),bool)
    active[:count] = selected.any(axis=0)[mask]
    ring = pinned.boundary(mesh.faces,len(active))
    active[ring] = False
    # Retain an outer ring of fixed faces to test the transition, too.
    margin = np.zeros_like(active)
    margin[mesh.faces[active[mesh.faces].any(axis=1)]] = True
    index = np.flatnonzero(margin[mesh.faces].any(axis=1))
    faces = mesh.faces[index]
    if not len(faces) or not np.isin(faces[faces>=count],ring).all():
        raise ValueError("Only the fixed subpixel outline can touch a regular patch")
    ids,inverse = np.unique(faces,return_inverse=True)
    tri = inverse.reshape(-1,3)
    x,y = np.rint(chart[ids,:2]).astype(int).T
    measured = ((ids<count)&usable[y,x])[tri].all(axis=1)
    paired = (ids<count)&v.valid[y,x]
    current = face_geometry(mesh.xyz[ids],tri)[0] @ cam.R.T
    target = current.copy()
    # Incomplete faces retain their previous direction as a constraint.
    # No normal lookup crosses the air gap below either arm.
    target[measured] = unit(directions[y,x].astype(float)[tri[measured]].sum(axis=1))
    original = current.copy()
    both = paired[tri].all(axis=1)
    original[both] = unit(v.normal[y,x].astype(float)[tri[both]].sum(axis=1))
    return Patch(chart,active,ids,tri,index,measured,paired,original,current,target)


def solve(study,mesh,marks,data,method):
    v,mask = study.trial.view,study.contact
    if method not in ("shared","planes","grazing","protect"):
        raise ValueError("Unknown steep surface trial")
    cam = v.camera
    ids,tri = data.vertices,data.triangles
    xy = data.chart[ids,:2]
    z = data.chart[ids,2]
    x,y = np.rint(xy).astype(int).T
    free = data.active[ids]
    mean = repeated_depth(study.solver,v)
    reference = z.copy()
    paired = free&data.paired
    reference[paired] += .2*(mean[y[paired],x[paired]]-z[paired])
    free = paired if method=="shared" else free
    target = data.original if method=="shared" else data.target
    weight = np.where(data.paired,1.,.125)
    job = projective.objective(xy,tri,cam,z,reference,z,weight,target,
                               length=.005,gain=12.)
    # Near grazing incidence, a small angular correction can require a large
    # change in depth slope. Retain the absolute displacement penalty.
    job.motion *= .02
    mismatch = np.linalg.norm(data.current-target,axis=1)
    job.area *= np.minimum(1.,np.deg2rad(5.)/np.maximum(.01,mismatch))
    if method=="protect":
        job = dihedral.preserve(job,20.,floor=2.)
    elif method!="planes":
        job = dihedral.preserve(job,60.)
    depth,costs = pinned.solve(job,free,passes=5)
    xyz = mesh.xyz.copy()
    xyz[ids[free]] = cam.unproject(np.column_stack((xy[free],depth[free]))).astype("f")
    if not np.array_equal(xyz[~data.active],mesh.xyz[~data.active]):
        raise ValueError("Moved an exterior vertex")
    changed = np.any(xyz!=mesh.xyz,axis=1)
    intended = np.zeros_like(v.z)
    intended[mask] = xyz[:int(mask.sum()),2]
    delta = np.abs(depth[free]-z[free])*1000
    return replace(mesh,xyz=xyz),marks,intended,dict(method=method,costs=costs,
        selected=int(free.sum()),changed=int(changed.sum()),
        unpaired=int((free&~data.paired).sum()),
        shiftMm=np.percentile(delta,[50,95,100]).round(6).tolist())
