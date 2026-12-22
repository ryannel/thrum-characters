"""Preserve all open edges on the revised front and resolve measured local turns."""
import argparse
from pathlib import Path

import numpy as np

from h3_contact_review import Study, read, HERE, atomic, encode, digest, front
from h3_confirmed_review import PIN as BASE
import h3_edge_detail as detail

PIN = "edge-fit.json"
LABELS = {
    "fixed": ("Fixed outline", "Carry the interior depth fit up to the exact earlier edges. Hold every open edge from Traced fold, including the finger contacts."),
    "local": ("Local planes", "Fit observed turns on the existing triangles with the boundary fixed. Compare against Fixed outline at the knuckles."),
    "split": ("Finer folds", "Use the same local planes with extra triangles where the predicted direction changes rapidly. Additional vertices have no measured support."),
}


def experiment():
    prev = read(HERE/"coupled-fit.json")
    study = Study(Path(BASE).stem,prev["optics"]["factor"])
    if (study.base["optics"]["camera"]!=prev["optics"]["camera"] or
            study.pin["baseline"]!=read(HERE/"jaw-fit.json")["report"] or
            study.pin["choice"]!="bounded"):
        raise ValueError("Check prior camera and depth study")
    return study


def basis(study):
    def get(key):
        row,mesh,supported = front.restore(study.base["methods"][key])
        if row["glb"]!=study.pin["methods"][key]["mesh"]:
            raise ValueError("Changed boundary or depth evidence")
        return mesh,supported
    old,marks = get("follow")
    fitted,support = get("bounded")
    if not np.array_equal(marks,support):
        raise ValueError("Changed sample support")
    return old,fitted,marks


def compare():
    study = experiment()
    keep = ("previous","body","narrow","detail","follow","bounded")
    mask = study.contact
    extra = {}
    files = [Path(__file__),Path(detail.__file__),Path(detail.pinned.__file__),
             Path(detail.projective.__file__),Path(detail.turns.__file__),
             HERE/"h3_refine.py",HERE/"h3_jaw_fit.py", HERE/"h3_front_folds.py"]
    sig = dict(parent=study.pin["report"],code={p.name:digest(p) for p in files})
    old,other,support = basis(study)
    fixed,ring = detail.interior(study.trial.view.camera,old,other)
    for key,label in LABELS.items():
        def solve():
            info = dict(fixed=len(ring),method=key)
            model,measured = fixed,support
            if key!="fixed":
                model,measured,info["patches"] = detail.refine(study,fixed,support,ring,
                                                               subdivide=key=="split")
            target = np.zeros_like(study.trial.view.z)
            target[mask] = model.xyz[:int(mask.sum()),2]
            return model,measured,target,info
        extra[key] = study.build(key,label,mask,solve,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],mask),"split")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different reloaded hollow or measurements")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=split&before=1&versus=fixed")
