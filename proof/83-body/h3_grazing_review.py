"""Compare angular fit alone with preserving changes between steep planes."""
import argparse
from functools import partial
from pathlib import Path

import h3_grazing_fit as fit
from h3_tangent_review import diagonal,control,read,HERE,front,atomic,encode,digest

PIN = "grazing-fit.json"
LABELS = {
    "shared": ("Paired samples", "Fit the turns only where both depth and direction were accepted. Gaps in that joint mask stay fixed."),
    "planes": ("Steep planes", "Allow interior normals without a paired depth. Fit the planes without asking neighbouring faces to match the measured turns."),
    "grazing": ("Strong correction", "Give every neighbouring change the same strong influence. Check for loss of fine folds."),
    "protect": ("Preserve folds", "Use unpaired interior directions. Reduce the correction where the source normals already turn. Face, hands, feet and open edges stay fixed."),
}


def compare():
    study = diagonal.experiment()
    anchor = control(study,"tangent","tangent")
    data = fit.patch(study,anchor[1])
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {key:control(study,doc,key)[0] for doc,key in
             (("diagonal","corner"),("tangent","linear"))}
    extra["tangent"] = anchor[0]
    modules = (fit,fit.dihedral,fit.pinned,fit.projective)
    code = [Path(__file__),*[Path(t.__file__) for t in modules],
            HERE/"h3_range_balance.py",HERE/"h3_fan_fit.py",HERE/"h3_colour.py",
            HERE/"h3_front_resolution.py",HERE/"h3_front_observe.py"]
    sig = dict(control=anchor[0]["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,*anchor[1:],data,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"protect")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Changed steep surface proposal")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=protect&before=1&versus=tangent")
