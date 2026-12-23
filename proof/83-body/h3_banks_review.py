"""Publish the separate jaw-bank solve and bounded control against the same source, camera and support."""
import argparse
from functools import partial
from pathlib import Path

import h3_banks_fit as fit
from h3_chin_review import span
from h3_tangent_review import control, diagonal, read, read_build, BANK, HERE, front, atomic, encode, digest

PIN = "banks-fit.json"
LABELS = {
    "boundedbanks": ("Bounded jaw", "Keep each measured jaw sample within 19.9 mm of the original full body prediction. Inspect the neck at the left edge."),
    "banks": ("Separate slopes", "Solve each visible side against the registered head directions. The underside is inferred. Check the conflicting body range at the left edge."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"joint","joint")
    patch = span(study)
    old = read(HERE/"joint-fit.json")
    previous = read_build(BANK,old["report"])["front"]
    extra = {k:previous["methods"][k] for k in previous["order"]}
    modules = (fit,fit.layers,fit.layers.projective,fit.layers.turns)
    code = [Path(m.__file__) for m in modules]+[HERE/"h3_jaw_fit.py",
            HERE/"h3_edge_detail.py",HERE/"h3_chin_fit.py",HERE/"h3_range_balance.py"]
    sig = dict(span=list(patch),control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,patch,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    result = study.compare((),extra,dict.fromkeys(extra,study.contact),fit.MAIN)
    if any(result["methods"][k]!=v for k,v in old["methods"].items()):
        raise ValueError("A previous surface or measurement changed")
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different jaw comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("Baked measurements",measured["report"])
