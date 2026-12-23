"""Recover the lower part of the head window without crossing the jaw."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from h3_review_detail import crop_camera
from h3_edge_detail import SIZE, read, unit
from h3_jaw_fit import inputs
from depth.rays import face_geometry
from depth.integration import lines, pinned, projective, sampled, tangents, turns


GAIN = {"loose":0., "firm":20., "neck":1.2, "adaptive":8.}


@dataclass
class Patch:
    ids: np.ndarray
    triangles: np.ndarray
    chart: np.ndarray
    weight: np.ndarray
    measured: np.ndarray
    valid: np.ndarray
    target: np.ndarray
    admitted: np.ndarray
    clearance: float


def confidence(p, q, ring, shape, box, field, curve):
    """Leave a collar around the fitted jaw, fading directions at the window edges."""
    if field.shape!=(1024,768,3) or p.shape!=q.shape or p.ndim!=2 or p.shape[1]!=2:
        raise ValueError("Check registered head and front coordinates")
    u,v = q.T
    window = (v>660.)&(v<1000.)&(u>42.)&(u<725.)
    ids = np.flatnonzero(window)
    x,y = p[ids].T
    # Carry the end heights to either side. Evaluating a polynomial well
    # beyond the observed jaw can turn the mask back onto the cheeks.
    below = curve.signed(x.clip(curve.start,curve.end),y)
    clearance = cKDTree(p[ring]).query(p[ids])[0]
    gate = lines.confidence(field,np.linalg.norm(field,axis=2)>.8)
    weight = np.zeros(len(p))
    weight[ids] = (turns.ramp(below,12.,18.)*turns.ramp(clearance,2.,5.)*
                   turns.ramp(1000.-v[ids],0.,24.)*
                   turns.ramp(np.minimum(u[ids]-42.,725.-u[ids]),0.,24.)*
                   read(gate,p[ids],shape,box))
    if not (weight>0.).any():
        raise ValueError("No direction evidence below the jaw")
    return weight,float(below[weight[ids]>0.].min())


def patch(study, mesh):
    view = study.trial.view
    camera = view.camera
    _,tight,box,curve = inputs(study)
    frame = dict(shape=view.z.shape,camera=camera.record())
    sensor = crop_camera(frame,SIZE,box,tight.shape[:2])
    if not np.array_equal(camera.R,np.eye(3)):
        raise ValueError("Use the centred front camera")
    chart = camera.project(mesh.xyz)
    q = sensor.project(mesh.xyz)[:,:2]
    ring = pinned.boundary(mesh.faces,len(chart))
    w,clearance = confidence(chart[:,:2],q,ring,view.z.shape,box,tight,curve)
    selected = (w[mesh.faces]>0.).any(axis=1)
    ids,inv = np.unique(mesh.faces[selected],return_inverse=True)
    tri = inv.reshape(-1,3)
    xy = chart[ids,:2]
    previous = face_geometry(mesh.xyz[ids],tri)[0]
    centre = xy[tri].mean(axis=1)
    direction = unit(read(tight,centre,view.z.shape,box))
    admitted = np.linalg.norm(direction,axis=1)>.75
    direction[~admitted] = previous[~admitted]
    power = w[ids][tri].mean(axis=1)**.35
    target = tangents.transfer(previous,direction,power,linear=True)
    x,y = np.rint(xy).astype(int).T
    raw = ids<int(study.contact.sum())
    if not np.allclose(xy[raw],np.stack((x,y),axis=1)[raw],rtol=0.,atol=.001):
        raise ValueError("Original grid positions changed")
    valid = raw&view.valid[y,x]
    return Patch(ids,tri,chart[ids],w[ids],view.normal[y,x],valid,target,admitted,clearance)


def solve(study,mesh,marks,data,method):
    if method not in GAIN:
        raise ValueError("Unknown neck trial")
    cam = study.trial.view.camera
    xy,z = data.chart[:,:2],data.chart[:,2]
    area = projective.coefficients(xy,data.triangles,cam)[1]
    prior = pinned.area_weighted(data.triangles,area,len(xy))
    prior += 5.*(1.-data.weight)**4 + data.valid.astype(float)
    job = projective.objective(xy,data.triangles,cam,z,z,z,prior,data.target,length=.0015,gain=0.)
    job.area *= data.admitted
    if GAIN[method]:
        weight = None
        if method=="adaptive":
            # Use the same line confidence that selected the patch, before
            # any magnitude adjustment to the target. A coherent high
            # frequency should still get a small vote from the broad map.
            strength = data.weight[data.triangles].mean(axis=1)
            weight = .05+.95*(1.-strength)**3
        job = sampled.constrain(job,data.measured,data.valid,gain=GAIN[method],weight=weight)
    free = data.weight>0.
    depth,costs = pinned.solve(job,free,passes=3)
    change = .00075*np.tanh((depth[free]-z[free])/.00075)
    xyz = mesh.xyz.copy()
    xyz[data.ids[free]] = cam.unproject(np.column_stack((xy[free],z[free]+change))).astype("f")
    intended = np.zeros_like(study.trial.view.z)
    mask = study.contact
    intended[mask] = xyz[:int(mask.sum()),2]
    return replace(mesh,xyz=xyz),marks,intended,dict(method=method,costs=costs,
        edited=int(np.any(xyz!=mesh.xyz,axis=1).sum()),free=int(free.sum()),
        measured=int(data.valid.sum()),gain=GAIN[method],jawMargin=round(data.clearance,6),
        shiftMicrons=np.percentile(np.abs(change)*1.e6,[50,95,100]).round(5).tolist())
