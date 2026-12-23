"""Compare unsupported hand edges on one fixed, open front."""
import argparse
from functools import partial
from pathlib import Path

from h3_chin_review import diagonal,control,read,HERE,front,atomic,encode,digest
import h3_perimeter_fit as fit

PIN = "perimeter-fit.json"
LABELS = {
    "border": ("Outline only", "Vary the inferred contour in depth while keeping the next row fixed."),
    "direct": ("Directions only", "Let the first unmeasured row follow the contour. Fit each plane to the hand crop."),
    "resist": ("Restrict movement", "Resist changes in height. Compare original normals at measured corners and turns at shared edges."),
    "perimeter": ("Hand outline", "Use the direction and the change of direction at the edge. Fix measured points and the finger contacts."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"web","web")
    hands = fit.region(study,mesh,marks)
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {key:control(study,doc,key)[0] for doc,key in
             (("diagonal","corner"),("tangent","linear"),("tangent","tangent"))}
    extra["web"] = anchor
    modules = (fit,fit.dihedral,fit.projective,fit.pinned,fit.sampled,fit.sampled.fan)
    code = [Path(__file__),*[Path(t.__file__) for t in modules],
            HERE/"h3_edge_detail.py", HERE/"h3_jaw_fit.py", HERE/"h3_chin_fit.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,hands,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"perimeter")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different hand outline comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=perimeter&before=1&versus=web")
