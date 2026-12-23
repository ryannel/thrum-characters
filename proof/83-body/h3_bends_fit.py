"""Compare a constrained bend correction on the same four close-ups."""
from dataclasses import replace
import numpy as np

from h3 import SIZE
from h3_fan_fit import registered
from h3_range_balance import repeated_depth
from h3_review_detail import crop_camera
from h3_balance_detail import training, base as capture
from depth.section import outward
from depth.integration import bends, pinned

REGIONS = ("hand0","hand1","foot0","foot1")
MAIN = "bends"
METHODS = {
    "localbend": bends.Options(),
    MAIN: bends.Options(change=14.,close=1.5,chord=2.,body=6.,bend=.35),
}


def solve(study,mesh,marks,method=MAIN):
    options = METHODS[method]
    data,window = training(study.solver,study.plan)
    v,mask = study.trial.view,study.contact
    base = v.camera
    chart = registered(base,mesh.xyz,mask)
    count = int(mask.sum())
    repeat = repeated_depth(study.solver,v)
    frame = dict(shape=v.z.shape,camera=base.record())
    xyz = mesh.xyz.copy()
    allowed = np.zeros(len(chart),bool)
    report = {}
    for name in REGIONS:
        field,_,box = study.fields[name]
        h,w = field.shape[:2]
        suffix = capture.REGIONS[name][0]
        sensor,*_,inside = capture.crop_pair(study.solver.folder,data,window,suffix)
        if tuple(sensor)!=tuple(box):
            raise ValueError("Different colour sensor windows")
        cam = crop_camera(frame,SIZE,box,(h,w))
        crop = cam.project(mesh.xyz)
        near = ((crop[:,:2]>=-8)&(crop[:,:2]<np.array([w,h])+8)).all(1)
        ids,inv = np.unique(mesh.faces[near[mesh.faces].any(axis=1)],return_inverse=True)
        tri = inv.reshape(-1,3)
        x,y = np.rint(chart[ids,:2]).astype(int).T
        measured = (ids<count)&v.valid[y,x]
        edited,note = bends.adjust(cam,mesh.xyz[ids],tri,field,inside,v.normal[y,x],
                                   measured,v.z[y,x],repeat[y,x],base.scale,options=options)
        changed = np.any(edited!=mesh.xyz[ids],axis=1)
        selected = ids[changed]
        if not len(selected) or allowed[selected].any():
            raise ValueError("Check local support and overlap")
        allowed[selected] = True
        xyz[selected] = edited[changed]
        delta = abs(xyz[selected,2]-mesh.xyz[selected,2])*1000.
        report[name] = dict(note,moved=len(selected),movementMm=np.percentile(delta,[50,95,100]).round(6).tolist())
    moved = np.any(xyz!=mesh.xyz,axis=1)
    if (not moved.any() or (moved&~allowed).any() or allowed[pinned.boundary(mesh.faces,len(xyz))].any()
            or not np.isfinite(xyz).all() or not outward(base.project(xyz).astype("f"),mesh.faces).all()):
        raise ValueError("Unexpected change at an outline, a cut or a fixed point")
    heights = np.zeros_like(v.z)
    heights[mask] = xyz[:count,2]
    return (replace(mesh,xyz=xyz),marks,heights,
            dict(method=method,moved=int(moved.sum()),regions=report))
