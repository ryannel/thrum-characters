"""Audit small neck folds and the full set of triangles incident on each ray."""
import argparse

import numpy as np

from h3_neck_review import fit,diagonal,control,read,HERE,front,atomic,encode,PIN,LABELS
from h3_front_observe import angle
from h3_tangent_audit import (audit as previous, compare, prepare, SIZE, face_geometry,
                              crop_camera, raster_camera, changes, excess)
from h3_fan_review import repeated_depth
from depth.integration import fan

FILE = "neck-checks.json"
MENU = "neck-study.json"


def audit(study,pin):
    check = previous(study,pin)
    _,broad,support = control(study,"grazing","protect")
    data = fit.patch(study,broad)
    active = np.zeros(len(support),dtype=bool)
    active[data.ids[data.weight>0.]] = True
    v = study.trial.view
    x,y = np.rint(data.chart[data.valid,:2]).astype(int).T
    mean = repeated_depth(study.solver,v)
    with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as raw:
        test = prepare(study.solver.folder,raw,study.plan,"head")
    neck = test.inner&(np.arange(len(test.inner))[:,None]>732)
    tight = study.fields["head"][0]

    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        if key not in ("protect",*LABELS):
            return stats
        if (not np.array_equal(mesh.faces,broad.faces) or not np.array_equal(marks,support)
                or not np.array_equal(mesh.xyz[~active],broad.xyz[~active])):
            raise ValueError("Geometry changed outside the neck")
        edited = int(np.any(mesh.xyz!=broad.xyz,axis=1).sum())
        if key in LABELS:
            info = row["diagnostic"]["detail"]
            if (edited!=info["edited"] or int(active.sum())!=info["free"] or
                    info["measured"]!=len(x) or info["method"]!=key):
                raise ValueError("Neck edit changed on export")
        normals = face_geometry(mesh.xyz,mesh.faces)[0] @ v.camera.R.T
        cam = crop_camera(row["frames"][0],SIZE,test.box,test.mask.shape)
        ids,_,_ = raster_camera(cam,cam.project(mesh.xyz),mesh.faces,*test.mask.shape[::-1])
        pred = np.where((ids>=0)[...,None],normals[ids],0.)
        local = changes(tight,test.adjusted,pred,neck)
        local["extra"] = excess(tight,test.adjusted,pred,neck)
        # Include every incident triangle, including those just outside the
        # active patch. A tie in the rasterizer must not decide this test.
        adjacent = np.zeros(len(support),dtype=bool)
        adjacent[data.ids[data.valid]] = True
        mask = adjacent[mesh.faces].any(axis=1)
        vertices,tri = np.unique(mesh.faces[mask],return_inverse=True)
        observed = np.zeros((len(vertices),3))
        observed[np.searchsorted(vertices,data.ids[data.valid])] = v.normal[y,x]
        low,_ = fan.bounds(tri.reshape(-1,3),observed,normals[mask])
        all_faces = low[np.searchsorted(vertices,data.ids[data.valid])]>=np.cos(np.deg2rad(5.))
        ok = angle(normals[hit[y,x]],v.normal[y,x])<=5.
        depth = np.abs(height[y,x]-v.z[y,x])<=.001
        repeated = np.abs(height[y,x]-mean[y,x])<=.001
        tests = dict(depth=depth,repeat=repeated,normal=ok,every=all_faces,both=depth&ok,
                     common=depth&repeated&all_faces)
        local["rays"] = dict(count=len(x),**{k:int(a.sum()) for k,a in tests.items()})
        local["edited"] = edited
        stats["neck"] = local
        return stats
    return inspect


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    measurements,paper = compare(pin,study=study,refined=("cycle","corner","linear","tangent","protect",*LABELS),
                                 adjacent=audit(study,pin))
    if args.check:
        if measurements!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different neck audit")
    else:
        atomic(front.DEST/FILE,encode(measurements))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
