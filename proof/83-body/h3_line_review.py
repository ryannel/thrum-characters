"""Compare coherent folds with a stricter incidence limit on the same hollow."""
import argparse
from pathlib import Path

import numpy as np

from h3_contact_review import Study, read, HERE, atomic, encode, digest, front
from h3_edge_review import PIN as BASE
import h3_edge_detail as detail
import h3_line_detail as line


PIN = "line-fit.json"
LABELS = {
    "facing": ("Facing camera", "Give more weight to folds facing the camera. Inspect how much of the toes and eyes is lost."),
    "lines": ("Continuous folds", "Fit pronounced bends and narrow lines. Discount faint isolated changes. Check for dents at the dark forehead spots and for folded skin on the hands."),
}


def experiment():
    prev = read(HERE/"coupled-fit.json")
    study = Study(Path(BASE).stem,prev["optics"]["factor"])
    if (study.base["optics"]["camera"]!=prev["optics"]["camera"] or
            study.pin["baseline"]!=read(HERE/"confirmed-fit.json")["report"] or
            study.pin["choice"]!="split"):
        raise ValueError("Check prior camera and edge study")
    return study


def compare():
    study = experiment()
    keep = ("previous","body","narrow","detail","follow","fixed","local","split")
    mask = study.contact
    extra = {}
    files = [Path(__file__),Path(detail.__file__),Path(detail.pinned.__file__),
             Path(detail.projective.__file__),Path(detail.turns.__file__),
             Path(line.__file__),Path(line.lines.__file__),HERE/"h3_refine.py",
             HERE/"h3_jaw_fit.py", HERE/"h3_front_folds.py"]
    sig = dict(parent=study.pin["report"],code={p.name:digest(p) for p in files})
    row,fixed,support = front.restore(study.base["methods"]["fixed"])
    if row["glb"]!=study.pin["methods"]["fixed"]["mesh"]:
        raise ValueError("Changed boundary control")
    ring = detail.pinned.boundary(fixed.faces,len(fixed.xyz))
    for key,label in LABELS.items():
        def solve():
            weights = line.evidence(study,incidence=key=="facing")
            mesh,marks,patches = detail.refine(study,fixed,support,ring,subdivide=True,evidence=weights)
            target = np.zeros_like(study.trial.view.z)
            target[mask] = mesh.xyz[:int(mask.sum()),2]
            return mesh,marks,target,dict(method=key,fixed=len(ring),patches=patches)
        extra[key] = study.build(key,label,mask,solve,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],mask),"lines")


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
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=lines&before=1&versus=split")
