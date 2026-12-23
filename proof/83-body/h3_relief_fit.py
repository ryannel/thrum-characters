"""Preserve repeated fine bends in the hands and feet while keeping the open front."""
from dataclasses import replace
import numpy as np

from h3 import SIZE
from h3_fan_fit import registered
from h3_range_balance import repeated_depth
from h3_review_detail import crop_camera
from depth.rays import face_geometry
from depth.section import outward
from depth.integration import relief, pinned

REGIONS = ("hand0","hand1","foot0","foot1")
FIRM = dict(limit=10.,normal_gain=5.,falloff=8.,spans=((2,3.),(4,.25),(6,.1)))
METHODS = dict(shortspan=dict(spans=((2,1.),)),allspan={},multispan={},
               headguard=dict(limit=10.),safespan=dict(limit=10.),firmspan=FIRM,
               hinges=dict(FIRM,coupling=2.))


def solve(study,mesh,marks,method):
    v,mask = study.trial.view,study.contact
    base = v.camera
    chart = registered(base,mesh.xyz,mask)
    count = int(mask.sum())
    repeat = repeated_depth(study.solver,v)
    frame = dict(shape=v.z.shape,camera=base.record())
    xyz = mesh.xyz.copy()
    allowed = np.zeros(len(chart),bool)
    report = {}
    parts = (*REGIONS,"head") if method in ("allspan","headguard") else REGIONS
    for name in parts:
        field,_,box = study.fields[name]
        h,w = field.shape[:2]
        cam = crop_camera(frame,SIZE,box,(h,w))
        crop = cam.project(mesh.xyz)
        near = (np.min(crop[:,:2],axis=1)>=-5)&(np.min(np.array([w,h])-crop[:,:2],axis=1)>-5)
        ids,inv = np.unique(mesh.faces[near[mesh.faces].any(axis=1)],return_inverse=True)
        tri = inv.reshape(-1,3)
        planes = face_geometry(mesh.xyz[ids],tri)[0]@cam.R.T
        x,y = np.rint(chart[ids,:2]).astype(int).T
        measured = (ids<count)&v.valid[y,x]
        ix,z,note = relief.adjust(cam,crop[ids],tri,planes,field,v.normal[y,x].astype(float),
                                  measured,v.z[y,x],repeat[y,x],base.scale,**METHODS[method])
        selected = ids[ix]
        if not len(selected) or allowed[selected].any():
            raise ValueError("Check local support and overlap")
        allowed[selected] = True
        xyz[selected] = cam.unproject(np.column_stack([crop[selected,:2],z])).astype("f")
        delta = abs(xyz[selected,2]-mesh.xyz[selected,2])*1000.
        report[name] = dict(note,movementMm=np.percentile(delta,[50,95,100]).round(6).tolist())
    moved = np.any(xyz!=mesh.xyz,axis=1)
    if (not moved.any() or (moved&~allowed).any() or allowed[pinned.boundary(mesh.faces,len(xyz))].any()
            or not np.isfinite(xyz).all() or not outward(base.project(xyz),mesh.faces).all()):
        raise ValueError("Unexpected change at an outline, a cut or a fixed point")
    heights = np.zeros_like(v.z)
    heights[mask] = xyz[:count,2]
    return (replace(mesh,xyz=xyz),marks,heights,
            dict(method=method,moved=int(moved.sum()),regions=report))
