"""Publish the joint fit and controls against the same source, camera and support."""
import argparse
from functools import partial
from pathlib import Path

import h3_joint_fit as fit
from h3_tangent_review import control, diagonal, read, read_build, BANK, HERE, front, atomic, encode, digest

PIN = "joint-fit.json"
LABELS = {
    "loose": ("Free turns", "Test the same two ranges and incident normals without protecting prior turns. Check for new severe misses."),
    "fine": ("Fine spacing", "Move the same detailed surface with four samples between controls. Check the diagonal ripple."),
    "joint": ("Joint fit", "Allow six samples between controls. Keep the existing steep folds and open edges fixed. Test both ranges and each incident direction."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"profile","hinges")
    old = read(HERE/"profile-fit.json")
    previous = read_build(BANK,old["report"])["front"]
    extra = {k:previous["methods"][k] for k in previous["order"]}
    modules = (fit,fit.joint,fit.joint.broad,fit.joint.pinned,fit.joint.ray_height)
    code = [Path(m.__file__) for m in modules]+[Path(fit.joint.__file__).with_suffix(".cpp"),
            HERE/"h3_edge_detail.py",HERE/"h3_fan_fit.py",HERE/"h3_range_balance.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,key)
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
            raise ValueError("Different joint fit comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("Baked measurements",measured["report"])
