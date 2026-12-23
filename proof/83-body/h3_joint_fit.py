"""Fit one further displacement field to the existing signed open sheet."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np

from h3_range_balance import repeated_depth
from h3 import SIZE
from h3_edge_detail import read, unit
from h3_fan_fit import registered
from depth.rays import face_geometry
from depth.integration import joint, pinned

MAIN = "joint"
TRIALS = {
    MAIN: joint.Options(),
    "loose": joint.Options(stop_degrees=89., guard=0., local_guard=0., direction=0.),
    "fine": joint.Options(spacing=4),
}


def observations(view, visible, fields):
    """Same crop centres, rotations and bilinear interpolation as the broad fit."""
    y,x = np.nonzero(visible & view.valid)
    h,w = visible.shape
    px,py = (x+.5)*SIZE[0]/w, (y+.5)*SIZE[1]/h
    tight = np.zeros((len(y),3))
    for field,_,box in fields.values():
        a,b,c,d = box
        inside = (px>a)&(px<c)&(py>b)&(py<d)
        if tight[inside].any():
            raise ValueError("Overlapping local predictions")
        values = read(field,np.column_stack([x[inside],y[inside]]),view.z.shape,box)
        keep = np.linalg.norm(values,axis=1)>.8
        tight[np.flatnonzero(inside)[keep]] = unit(values[keep])
    return tight


def solve(study, mesh, marks, method=MAIN):
    view,mask = study.trial.view,study.contact
    cam = view.camera
    chart = registered(cam,mesh.xyz,mask)
    hit,_,height = view.render(mesh.xyz,mesh.faces)
    if not np.array_equal(hit>=0,mask):
        raise ValueError("Different open sheet")
    vertex = np.full(mask.shape,-1,int)
    vertex[mask] = np.arange(mask.sum())
    vertex[~view.valid] = -1
    tight = observations(view,mask,study.fields)
    normals = face_geometry(mesh.xyz,mesh.faces)[0]@cam.R.T
    chosen,h,stats = joint.fit(cam,chart,mesh.faces,normals,vertex,height,view.z,
                              repeated_depth(study.solver,view),view.normal,tight,
                              options=TRIALS[method])
    xyz = mesh.xyz.copy()
    xyz[chosen] = cam.unproject(np.column_stack([chart[chosen,:2],h])).astype("f")
    edited = (xyz!=mesh.xyz).any(axis=1)
    if (not edited.any() or not np.isfinite(xyz).all() or
            edited[pinned.boundary(mesh.faces,len(xyz))].any() or
            edited[:mask.sum()][~view.valid[mask]].any()):
        raise ValueError("A fit moved a fixed, inferred or boundary vertex")
    delta = abs(xyz[edited,2]-mesh.xyz[edited,2]).astype(float)*1000.
    stats.update(method=method,moved=int(edited.sum()),parameters=vars(TRIALS[method]),
                 movementMm=np.percentile(delta,[50,95,100]).round(6).tolist())
    intended = np.zeros_like(height)
    intended[mask] = xyz[:int(mask.sum()),2]
    return replace(mesh,xyz=xyz),marks,intended,stats


def inputs(st):
    return SimpleNamespace(trial=SimpleNamespace(view=st.view), contact=st.mask,
                           fields=st.fields, solver=st.solver)
