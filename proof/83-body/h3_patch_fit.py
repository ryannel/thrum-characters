"""Reconcile local range on the covered front without replacing its fine planes."""
from dataclasses import replace

import numpy as np
from scipy import ndimage

from h3_jaw_fit import inputs, SIZE
from h3_edge_detail import read, unit
from depth.rays import face_geometry
from depth.integration import patches, pinned, turns

# Keep these comparisons distinct even when a selector excludes a region.
METHODS = {"heights":(False,False), "frameguard":(True,False),
           "windows":(True,True), "headrange":(True,True)}


def window(shape,box):
    a,b,c,d = box
    if not (0<=a<c<=SIZE[0] and 0<=b<d<=SIZE[1]):
        raise ValueError("Check detail window")
    y,x = np.ogrid[:shape[0],:shape[1]]
    x,y = (x+.5)*SIZE[0]/shape[1],(y+.5)*SIZE[1]/shape[0]
    return (x>=a)&(x<c)&(y>=b)&(y<d)


def region(study,mesh):
    """Stop the displacement clear of the inferred join and the open edges."""
    v = study.trial.view
    repeated,_,_,curve = inputs(study)
    rim = pinned.boundary(mesh.faces,len(mesh.xyz))
    p = v.camera.project(mesh.xyz[rim])[:,:2]
    u,w = np.rint(p).astype(int).T
    edge = np.zeros_like(v.valid)
    edge[w,u] = True
    areas = {}
    claimed = np.zeros_like(v.valid)
    for name,(_,_,box) in study.fields.items():
        area = window(v.z.shape,box)&v.valid&study.contact
        if name=="head":
            y,x = np.nonzero(area)
            area[y,x] &= curve.distance(x,y)>13.
        if name.startswith("hand"):
            # A contact cut can have measured rays on both sides. The
            # validity mask alone would let its two open banks move.
            area &= ~ndimage.maximum_filter(edge,size=11)
        fade = turns.ramp(ndimage.distance_transform_edt(area),3.,21.)
        if not fade.any() or (claimed&(fade>0.)).any():
            raise ValueError("No detail region or overlapping observations")
        areas[name] = fade
        claimed |= fade>0.
    return repeated,areas


def solve(study,mesh,marks,regions,method):
    v,mask = study.trial.view,study.contact
    cam = v.camera
    repeated,areas = regions
    chart = cam.project(mesh.xyz)
    hit,_,height = v.render(mesh.xyz,mesh.faces)
    if not np.array_equal(hit>=0,mask):
        raise ValueError("Different initial chart")
    guard,crop = METHODS[method]
    vertex = np.full(v.z.shape,-1,int)
    vertex[mask] = np.arange(mask.sum())
    planes = face_geometry(mesh.xyz,mesh.faces)[0]@cam.R.T
    xyz = mesh.xyz.copy()
    allowed = np.zeros(len(chart),bool)
    report = {}
    for part in areas if method=="windows" else ("head",):
        fade = areas[part]
        tight = None
        if crop:
            field,_,box = study.fields[part]
            xy = np.column_stack(np.nonzero(fade)[::-1])
            tight = unit(read(field,xy,v.z.shape,box))
        ids,z,record = patches.fit(cam,chart,mesh.faces,planes,vertex,height,
                                   v.z,repeated,v.normal,fade,tight,protect=guard,trust=1. if crop else 0.)
        if allowed[ids].any():
            raise ValueError("Changing an overlapping vertex")
        allowed[ids] = True
        xyz[ids] = cam.unproject(np.column_stack((chart[ids,:2],z))).astype("f")
        delta = abs(xyz[ids,2]-mesh.xyz[ids,2])*1000.
        report[part] = dict(record,vertices=len(ids),moved=int(np.any(xyz[ids]!=mesh.xyz[ids],axis=1).sum()),
                            movementMm=np.percentile(delta,[50,95,100]).round(6).tolist())
    if allowed[pinned.boundary(mesh.faces,len(chart))].any():
        raise ValueError("A local range fit reached an open edge")
    if not np.isfinite(xyz).all() or not np.array_equal(mesh.xyz[~allowed],xyz[~allowed]):
        raise ValueError("Unexpected change outside the selected windows")
    intended = np.zeros_like(v.z)
    intended[mask] = xyz[:int(mask.sum()),2]
    return replace(mesh,xyz=xyz),marks,intended,dict(method=method,regions=report)
