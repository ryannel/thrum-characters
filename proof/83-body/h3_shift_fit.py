"""Evaluate the remaining broad pressure on the selected open front."""
from dataclasses import replace

import numpy as np
from scipy import ndimage

from h3 import SIZE
from h3_edge_detail import read, unit
from h3_fan_fit import registered
from h3_range_balance import repeated_depth
from depth.rays import face_geometry
from depth.integration import pinned, range_shift, turns

Options = range_shift.Options
METHODS = dict(directpull=Options(share=.50,reach=7.,slopes=.2,penalty=50.,direct=True,protect=False,local=False),
               framepull=Options(local=False), firmer=Options(share=.52,reach=3.,knee=1.2,slopes=.15,penalty=320.),
               guardedshift=Options())


def region(study,mesh):
    v,mask = study.trial.view,study.contact
    cam = v.camera
    chart = registered(cam,mesh.xyz,mask)
    hit,_,height = v.render(mesh.xyz,mesh.faces)
    if not np.array_equal(hit>=0,mask):
        raise ValueError("Check original support")
    rim = pinned.boundary(mesh.faces,len(mesh.xyz))
    u,t = np.rint(chart[rim,:2]).astype(int).T
    use = mask&v.valid
    use[t,u] = False
    # Freeze all open banks, including discontinuities inside the silhouette.
    safe = ndimage.distance_transform_edt(use)>4.
    fade = turns.ramp(ndimage.distance_transform_edt(safe),0.,14.)
    vertex = np.full(mask.shape,-1,int)
    vertex[mask] = np.arange(mask.sum())
    planes = face_geometry(mesh.xyz,mesh.faces)[0]@cam.R.T
    y,x = np.nonzero(fade>0.)
    h,w = mask.shape
    px,py = (x+.5)*SIZE[0]/w,(y+.5)*SIZE[1]/h
    tight = np.zeros((len(y),3))
    for field,_,box in study.fields.values():
        a,b,c,d = box
        inside = (px>a)&(px<c)&(py>b)&(py<d)
        if tight[inside].any():
            raise ValueError("Overlapping local predictions")
        values = read(field,np.column_stack([x[inside],y[inside]]),v.z.shape,box)
        keep = np.linalg.norm(values,axis=1)>.8
        tight[np.flatnonzero(inside)[keep]] = unit(values[keep])
    return dict(camera=cam,chart=chart,faces=mesh.faces,planes=planes,vertex=vertex,tight=tight,
                z=height,first=v.z,repeated=repeated_depth(study.solver,v),normal=v.normal,envelope=fade)


def solve(study,mesh,marks,inputs,method):
    cam = inputs["camera"]
    moved,out,note = range_shift.fit(**inputs,options=METHODS[method])
    xyz = mesh.xyz.copy()
    xyz[moved] = cam.unproject(np.column_stack((inputs["chart"][moved,:2],out))).astype("f")
    edited = (xyz!=mesh.xyz).any(axis=1)
    if (not edited.any() or not np.isfinite(xyz).all() or
            edited[pinned.boundary(mesh.faces,len(xyz))].any()):
        raise ValueError("Invalid change at an outline or cut")
    delta = abs(xyz[moved,2]-mesh.xyz[moved,2])*1000.
    note.update(method=method,moved=int(edited.sum()),movementMm=np.percentile(delta,[50,95,100]).round(6).tolist())
    intended = np.zeros_like(inputs["z"])
    intended[study.contact] = xyz[:int(study.contact.sum()),2]
    return replace(mesh,xyz=xyz),marks,intended,note
