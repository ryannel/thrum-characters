"""Publish the local bend fit against the same source, camera and support."""
import argparse
from functools import partial
from pathlib import Path

import h3_bends_fit as fit
from h3_front_extend import append
from h3_tangent_review import control, diagonal, read, HERE, front, atomic, encode, digest

PIN = "bends-fit.json"
LABELS = {
    "localbend": ("Local slopes", "Favour short bends and agreement at body points. Check for jagged edges between fingers."),
    fit.MAIN: ("Hands and feet", "Fit both sides of each visible edge and the rise across short folds. Check the same regions under light from the other side."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"banks","banks")
    old = read(HERE/"banks-fit.json")
    extra = {}
    modules = (fit,fit.bends,fit.bends.projective,fit.bends.relief,fit.bends.range_shift,
               fit.pinned,fit.capture,fit.bends.hinges)
    code = [Path(m.__file__) for m in modules]+[HERE/"h3_balance_detail.py",HERE/"h3_fan_fit.py",
            HERE/"h3_review_detail.py",HERE/"h3_range_balance.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return append(study,old,extra,fit.MAIN)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different bend comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("Baked measurements",measured["report"])
