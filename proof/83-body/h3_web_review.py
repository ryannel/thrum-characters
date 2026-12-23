"""Compare turns along four finger contacts on one fixed, open front."""
import argparse
from functools import partial
from pathlib import Path

from h3_chin_review import diagonal,control,read,HERE,front,atomic,encode,digest
import h3_web_fit as fit

PIN = "web-fit.json"
LABELS = {
    "anchored": ("Pin samples", "Keep every original point fixed. Fit only the triangles between them along each finger edge."),
    "excess": ("Large steps", "Reduce changes larger than those in the crop. Disregard which direction they turn."),
    "force": ("Strong fit", "Fit all changes along the edges, including small ones. Check the cost in lost fine turns."),
    "web": ("Along fingers", "Correct the direction and size of unexplained turns along each side. Keep every edge point fixed."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"broad","shared")
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {key:control(study,doc,key)[0] for doc,key in
             (("diagonal","corner"),("tangent","linear"),("tangent","tangent"))}
    extra["shared"] = anchor
    modules = (fit,fit.traces,fit.traces.dihedral,fit.projective,fit.pinned,fit.sampled,fit.sampled.fan,
               fit.tangents,fit.turns)
    code = [Path(__file__),*[Path(t.__file__) for t in modules],
            HERE/"h3_edge_detail.py", HERE/"h3_jaw_fit.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"web")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different finger comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=web&before=1&versus=shared")
