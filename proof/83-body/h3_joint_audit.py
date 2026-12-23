"""Audit joint depth fitting, including withheld offsets and wider crops."""
import argparse

import h3_shift_audit as prior
import h3_relief_audit as profile
from h3_joint_review import LABELS, PIN, HERE, front, atomic, read, encode, fit
from h3_relief_profiles import measure, SURFACES
from h3_joint_reserve import PIN as RESERVED

FILE = "joint-checks.json"
MENU = "joint-sections-study.json"
SIGNED = "joint-sections.json"


def audit(pin, sections, reserve):
    combined = read(HERE/"shift-reserve.json")
    combined.update(read(HERE/profile.RESERVED))
    if (pin["source"]!=reserve["photo"] or pin["samples"]!=reserve["samples"] or
            reserve["train"]["offsets"]!=[0,2] or reserve["test"]["offsets"]!=[1,3] or
            reserve["methods"]["hinges"]!=combined["hinges"]):
        raise ValueError("Check offset controls")
    combined.update(reserve["methods"])
    study = prior.diagonal.experiment()
    inspect,inferred = prior.audit(study,pin,combined,extensions=tuple(profile.LABELS),
                                   whole=tuple(LABELS))
    keys = ("scalp",*prior.LABELS,*profile.LABELS,*LABELS)
    result,paper = prior.compare(pin,study=study,refined=("cycle","corner","linear","tangent",*keys),
                                 adjacent=inspect,inferred=inferred)
    previous = read(HERE/profile.FILE)
    for k in ("geometry","fans","methods"):
        if any(result[k][name]!=entry for name,entry in previous[k].items()):
            raise ValueError("Changed original "+k)
    before = previous["geometry"]["hinges"]
    for key in LABELS:
        record = result["geometry"][key]
        if (record!=dict(before,minimumJawMm=record["minimumJawMm"]) or
                record["minimumJawMm"]<=0):
            raise ValueError("Changed native silhouette, open banks or jaw clearance")
    best = result["fans"][fit.MAIN]
    if best["profiles"]["newSevere"] or best["profiles"]["resolved"]:
        raise ValueError("The severe-error footprint changed")
    return result,prior.publish(paper,sections,read(HERE/profile.MENU))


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
        cli.error("Use the joint selection and recompute sections when checking")
    methods = (*SURFACES,*profile.LABELS,*LABELS)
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
