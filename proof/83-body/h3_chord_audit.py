"""Audit one narrow trial on the archived shell and the untouched predictions."""
import argparse

import numpy as np

from h3_chord_review import edge,diagonal,control,read,HERE,front,atomic,encode,PIN,LABELS
from h3_tangent_audit import audit as previous, compare

FILE = "chord-checks.json"
MENU = "chord-study.json"


def section(study,signal):
    """Horizontal transect selected only from colour at the centre of the first flagged patch."""
    mark = next(k for k,r in signal.crossings.items() if r["active"])
    mask = edge.regions(edge.pigment(study.photo.rgb))[mark]
    j = int(np.rint(np.nonzero(mask)[0].mean()))
    side = 1 if mark=="Left" else -1
    i = int(np.flatnonzero(mask[j])[-1 if side>0 else 0])
    x = i+side*np.arange(-24,25)
    v = study.trial.view
    if (x.min()<0 or x.max()>=mask.shape[1] or not (v.valid&study.contact)[j,x].all() or
            not mask[j,x[:25]].all() or mask[j,x[25:]].any()):
        raise ValueError("Check colour-only transect")
    def angles(n):
        if not (np.isfinite(n).all() and (np.linalg.norm(n,axis=1)>.8).all()):
            raise ValueError("Unmeasured transect")
        return np.degrees(np.arctan2(side*n[:,0],n[:,2])).round(4).astype(float).tolist()
    record = dict(region=mark,origin=[i,j],step=side,normal=angles(v.normal[j,x]),
                  depth=angles(signal.direction[j,x]))
    return record,lambda ids,normals:angles(normals[ids[j,x]])


def audit(study,pin):
    check = previous(study,pin)
    _,broad,support = control(study,"tangent","tangent")
    v = study.trial.view
    signal = edge.inspect(study)
    test,curve = section(study,signal)
    active = np.zeros(len(broad.xyz),bool)
    active[:int(study.contact.sum())] = signal.weight[study.contact]>0.
    active[edge.pinned.boundary(broad.faces,len(active))] = False

    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        normals = edge.face_geometry(mesh.xyz,mesh.faces)[0] @ v.camera.R.T
        stats["transect"] = curve(hit,normals)
        if key=="tangent":
            stats["rim"] = dict(controls=signal.checks,crossings=signal.crossings,profile=test)
        if key in LABELS:
            if (not np.array_equal(mesh.faces,broad.faces) or not np.array_equal(marks,support)
                    or not np.array_equal(mesh.xyz[~active],broad.xyz[~active])):
                raise ValueError("Moved geometry outside the flagged rim")
            moved = int(np.any(mesh.xyz!=broad.xyz,axis=1).sum())
            info = row["diagnostic"]["detail"]
            if (moved!=info["changed"] or int(active.sum())!=info["selected"] or
                    info["crossings"]!=signal.crossings or info["method"]!=key):
                raise ValueError("Unexpected change at the rim")
            for name in ("eyes","spots","regions"):
                if pin["methods"][key][name]!=pin["methods"]["tangent"][name]:
                    raise ValueError("Different results in a protected detail region")
            stats["adjustment"] = dict(selected=int(active.sum()),changed=moved,
                shiftMm=np.percentile(np.abs(mesh.xyz[active,2]-broad.xyz[active,2])*1000,
                                      [50,95,100]).round(6).tolist())
        return stats
    return inspect


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    measurements,paper = compare(pin,study=study,refined=("cycle","corner","linear","tangent",*LABELS),
                                 adjacent=audit(study,pin))
    for k in LABELS:
        if measurements["fans"][k]["blend"]!=measurements["fans"]["tangent"]["blend"]:
            raise ValueError("A local fold changed")
    if args.check:
        if measurements!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different rim tests")
    else:
        atomic(front.DEST/FILE,encode(measurements))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
