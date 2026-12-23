"""Publish the visible finger contacts against the same source, camera and support."""
import argparse
from functools import partial
from pathlib import Path

import h3_seams_fit as fit
from h3_front_extend import append
from h3_tangent_review import control, diagonal, read, HERE, front, atomic, encode, digest

PIN = "seams-fit.json"
LABELS = {
    "looseseams": ("Free slopes", "Follow the local plane on each finger. Preserve which finger is in front. Check side depth."),
    "seams": ("Centre samples", "Use the normal under each triangle, even where it can belong to a different finger."),
    "longsides": ("Wider correction", "Read from the same finger. Allow twelve grid steps for the surface to change. Check the next fold."),
    fit.MAIN: ("Finger contacts", "Within one step of contact, read the normal from the same finger. Keep the correction within six grid steps."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"bends","bends")
    old = read(HERE/"bends-fit.json")
    extra = {}
    modules = (fit,fit.bends,fit.bends.projective,fit.bends.relief,fit.separation,
               fit.pinned,fit.capture,fit.separation.layers,fit.separation.turns)
    code = [Path(m.__file__) for m in modules]+[HERE/"h3_fan_fit.py",HERE/"h3_review_detail.py"]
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
            raise ValueError("Different finger comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("Baked measurements",measured["report"])
