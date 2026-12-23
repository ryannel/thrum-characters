"""Extend the audited front with the jaw comparison and the independent depth split."""
import argparse
import numpy as np
import h3_shift_audit as prior
import h3_joint_audit as parent
from h3_banks_review import LABELS, PIN, HERE, front, atomic, read, encode, fit, control
from h3_banks_reserve import PIN as RESERVED
from h3_relief_profiles import measure, SURFACES

FILE = "banks-checks.json"
MENU = "banks-sections-study.json"
SIGNED = "banks-sections.json"


def audit(pin, sections, reserve):
    if (pin["source"]!=reserve["photo"] or pin["samples"]!=reserve["samples"] or
            reserve["train"]["offsets"]!=[0,2] or reserve["test"]["offsets"]!=[1,3] or
            reserve["methods"]["joint"]!=read(HERE/parent.RESERVED)["methods"]["joint"]):
        raise ValueError("Check offset controls")
    study = prior.diagonal.experiment()
    _,mesh,_ = control(study,"joint","joint")
    curve = fit.inputs(study)[-1]
    uv = study.trial.view.camera.project(mesh.xyz)
    allow = curve.distance(*uv[:,:2].T)<6.
    patch = dict(keys=LABELS,mesh=mesh,allow=allow)
    inspect,inferred = prior.audit(study,pin,reserve["methods"],patch=patch)
    previous = read(HERE/parent.FILE)
    result,paper = prior.compare(pin,study=study,refined=tuple(LABELS),prior=previous,
                                 audited=read(HERE/parent.MENU),adjacent=inspect,inferred=inferred)
    before = previous["geometry"]["joint"]
    for key in LABELS:
        record = result["geometry"][key]
        row = result["fans"][key]["shift"]
        if (record!=dict(before,minimumJawMm=record["minimumJawMm"],moved=record["moved"]) or
                record["minimumJawMm"]<=0):
            raise ValueError("Check native silhouette, open banks or jaw clearance")
        if (row["rimChange"]!=record["moved"]-before["moved"] or
                row["rimChange"]>np.count_nonzero(allow)):
            raise ValueError("Unexplained rim movement")
    return result,prior.publish(paper,sections,read(HERE/parent.MENU))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--sections-only",action="store_true")
    mode.add_argument("--resume",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    pin = read(base/PIN)
    if pin["choice"]!=fit.MAIN or (args.check and args.resume):
        cli.error("Use the jaw selection and recompute sections when checking")
    methods = (*SURFACES,*parent.profile.LABELS,*parent.LABELS,*LABELS)
    sections = read(base/SIGNED) if args.resume else measure(pin,methods)
    if sections["meshes"]!={k:pin["methods"][k]["mesh"] for k in methods}:
        raise ValueError("Different signed relief comparisons")
    if args.check:
        if sections!=read(HERE/SIGNED):
            raise ValueError("Different measured profiles")
    else:
        atomic(base/SIGNED,encode(sections))
    if not args.sections_only:
        result,paper = audit(pin,sections,read(base/RESERVED))
        if args.check:
            if result!=read(HERE/FILE) or paper!=read(HERE/MENU):
                raise ValueError("Different whole-body audit")
        else:
            atomic(base/FILE,encode(result))
            atomic(base/MENU,encode(paper))
        print("Front sections",paper["report"])
