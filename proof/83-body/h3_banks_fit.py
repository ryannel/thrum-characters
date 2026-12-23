"""An Orla front patch that stops the measured slope at the visible jaw edge."""
from dataclasses import replace
import numpy as np

from h3_chin_fit import inputs, read, unit
from depth.integration import layers
from depth.section import outward

MAIN = "banks"
TRIALS = {
    # A depth-bounded control keeps the historical broad comparison visible.
    "boundedbanks": dict(limit=.0199),
    MAIN: dict(limit=None),
}


def region(view, mesh, marks, span, curve, *, radius=8.):
    """Clip the local problem with a fixed collar. Keep both lips of the cut."""
    a,b = span
    if not (0<a<b<=len(mesh.xyz) and (b-a)%2==0 and not marks[a:b].any()):
        raise ValueError("Check inferred jaw vertices")
    chart = view.camera.project(mesh.xyz)
    distance = curve.distance(*chart[:,:2].T)
    include = (distance[mesh.faces]<radius).any(axis=1)
    ids,inv = np.unique(mesh.faces[include],return_inverse=True)
    strip = (ids>=a)&(ids<b)
    faces = inv.reshape(-1,3)
    bridge = strip[faces].all(axis=1)
    if strip.sum()!=b-a or bridge.sum()!=b-a-2:
        raise ValueError("Incomplete jaw connector")
    return ids,faces,bridge,chart[ids],distance[ids]


def solve(study, mesh, marks, span, method=MAIN):
    view,mask = study.trial.view,study.contact
    cam = view.camera
    _,tight,box,curve = inputs(study)
    ids,faces,bridge,chart,distance = region(view,mesh,marks,span,curve)
    xy = chart[:,:2]
    faces = faces[~bridge]
    centres = xy[faces].mean(axis=1)
    target = unit(read(tight,centres,view.z.shape,box))
    x,y = np.rint(xy).astype(int).T
    count = int(mask.sum())
    measured = (ids<count)&view.valid[y,x]
    selected,z = layers.project(cam,chart,faces,target,distance,curve.distance(*centres.T),
                                measured,view.z[y,x],**TRIALS[method])
    move = ids[selected]
    xyz = mesh.xyz.copy()
    xyz[move] = cam.unproject(np.column_stack([xy[selected],z])).astype("f")
    a,b = span
    gap = (xyz[a:b:2,2]-xyz[a+1:b:2,2])*1000.
    if not (gap>0.).all() or not outward(cam.project(xyz).astype("f"),mesh.faces).all():
        raise ValueError("Fold reversed on export")
    delta = abs(xyz[move,2]-mesh.xyz[move,2])*1000.
    note = dict(method=method,moved=int(np.any(xyz!=mesh.xyz,axis=1).sum()),
                gapMm=np.percentile(gap,[0,50,100]).round(6).tolist(),
                movementMm=np.percentile(delta,[50,95,100]).round(6).tolist(),
                measuredMm=np.percentile(delta[measured[selected]],[50,95,100]).round(6).tolist())
    intended = np.zeros_like(view.z)
    intended[mask] = xyz[:count,2]
    return replace(mesh,xyz=xyz),marks,intended,note
