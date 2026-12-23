"""Audit local directions, depths and repeated turns on the exported open front."""
import argparse

import numpy as np
from scipy import ndimage

from h3_patch_review import fit, diagonal, control, read, HERE, front, atomic, encode, PIN, LABELS
from h3_tangent_audit import audit as previous, compare
from h3_patch_controls import controls
from h3_broad_audit import agreement, ripple
from h3_front_observe import angle
from depth.integration import fan

FILE = "patch-checks.json"
MENU = "patch-study.json"


def audit(study,pin,reserve):
    check = previous(study,pin)
    _,old,support = control(study,"arc","arcs")
    _,base,_ = control(study,"web","web")
    inferred = np.any(old.xyz!=base.xyz,axis=1)
    del base
    v,mask = study.trial.view,study.contact
    repeated,areas = fit.region(study,old)
    chart = v.camera.project(old.xyz)
    selected = {k:ndimage.map_coordinates(a,chart[:,:2].T[::-1],order=1,mode="constant")>0.
                for k,a in areas.items()}
    y,x = np.nonzero(areas["head"]>0.)
    field,_,box = study.fields["head"]
    tight = fit.unit(fit.read(field,np.column_stack((x,y)),v.z.shape,box))
    vertex = np.flatnonzero((areas["head"]>0.)[mask])
    planes = fit.face_geometry(old.xyz,old.faces)[0]@v.camera.R.T
    normal = v.normal[y,x].astype(float)
    precise = fit.patches.consensus(vertex,planes,old.faces,normal,tight,1.)>0.
    local = selected["head"]
    faces = old.faces[local[old.faces].any(axis=1)]
    before = fit.face_geometry(old.xyz,faces)[0]
    target = np.zeros_like(old.xyz)
    target[vertex] = normal
    inherited = read(HERE/"arc-checks.json")["geometry"]["arcs"]["moved"]

    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        if key not in ("arcs",*LABELS):
            return stats
        if not np.array_equal(mesh.faces,old.faces) or not np.array_equal(marks,support):
            raise ValueError("Changed triangles or measured support")
        moved = np.any(mesh.xyz!=old.xyz,axis=1)
        parts = [] if key=="arcs" else list(areas) if key=="windows" else ["head"]
        allowed = np.zeros_like(moved)
        windows = {}
        for name,fade in areas.items():
            w = selected[name]
            if name in parts:
                allowed |= w
                detail = row["diagnostic"]["detail"]["regions"][name]
                if (int((moved&w).sum())!=detail["moved"] or int(w.sum())!=detail["vertices"] or
                        int((fade>0.).sum())!=detail["samples"]):
                    raise ValueError("Different patch after export")
            elif pin["methods"][key]["regions"][name]!=pin["methods"]["arcs"]["regions"][name]:
                raise ValueError("Unrelated detail score changed")
            yi,xi = np.nonzero(fade>0.)
            if (hit[yi,xi]<0).any():
                raise ValueError("Missing hit inside the detail window")
            n = fit.face_geometry(mesh.xyz,mesh.faces[hit[yi,xi]])[0]@v.camera.R.T
            z = height[yi,xi].astype(float)
            windows[name] = agreement(z-v.z[yi,xi],z-repeated[yi,xi],angle(n,v.normal[yi,xi]))
        if (moved&~allowed).any() or (allowed&inferred).any():
            raise ValueError("An edit reached a fixed or inherited vertex")
        after = fit.face_geometry(mesh.xyz,faces)[0]
        worst,_ = fan.bounds(faces,target,after@v.camera.R.T)
        deg = np.degrees(np.arccos(worst[vertex].clip(-1.,1.)))
        pred = height[y,x].astype(float)
        all_faces = agreement(pred-v.z[y,x],pred-repeated[y,x],deg)
        distance = abs(mesh.xyz[local,2]-old.xyz[local,2])*1000.
        held = reserve["methods"][key]
        stats["patch"] = dict(edited=int(moved.sum()),inherited=inherited,windows=windows,
                              band=ripple(height,areas["head"]>0.),all=all_faces,
                              shiftMm=np.percentile(distance,[50,95,100]).round(6).tolist(),
                              tilt=np.percentile(angle(before,after),[50,95,99,100]).round(6).tolist(),
                              precise=int(precise.sum()),held=held["faceWindow"],
                              blocks=held["surface"]["blocks"],wide=pin["methods"][key]["regions"]["head"])
        print(key,windows["head"]["joint"],all_faces["joint"],stats["patch"]["shiftMm"],flush=True)
        return stats
    return inspect,dict.fromkeys(("arcs",*LABELS),inferred)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    inspect,inferred = audit(study,pin,read(base/"patch-reserve.json"))
    result,paper = compare(pin,study=study,refined=("cycle","corner","linear","tangent","arcs",*LABELS),
                           adjacent=inspect,inferred=inferred)
    result["controls"] = controls()
    original = read(HERE/"arc-checks.json")["geometry"]["arcs"]
    for key in ("arcs",*LABELS):
        if result["geometry"][key]!=original:
            raise ValueError("Changed native silhouette or open banks")
        if key!="windows" and result["folds"][key]!=result["folds"]["arcs"]:
            raise ValueError("Changed a hand detail during a head fit")
    if args.check:
        if result!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different patch audit")
    else:
        atomic(front.DEST/FILE,encode(result))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
