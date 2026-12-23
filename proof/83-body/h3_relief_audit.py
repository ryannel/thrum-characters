"""Audit signed folds, range agreement, severe errors and the exported silhouette."""
import argparse

import h3_shift_audit as prior
from h3_relief_review import LABELS, PIN, HERE, front, atomic, read, encode
from h3_relief_profiles import measure, SURFACES
from h3_relief_controls import score
from h3_relief_reserve import PIN as RESERVED

FILE = "profile-checks.json"
MENU = "profile-study.json"
SIGNED = "profile-sections.json"


def audit(pin,profile,reserve):
    combined = read(HERE/"shift-reserve.json")
    if (combined["guardedshift"]!=reserve["guardedshift"] or
            set(reserve)!={"guardedshift",*LABELS}):
        raise ValueError("Check the two-offset comparison")
    combined.update(reserve)
    study = prior.diagonal.experiment()
    inspect,inferred = prior.audit(study,pin,combined,extensions=tuple(LABELS))
    keys = ("scalp",*prior.LABELS,*LABELS)
    result,paper = prior.compare(pin,study=study,refined=("cycle","corner","linear","tangent",*keys),
                                 adjacent=inspect,inferred=inferred)
    original = read(HERE/"scalp-checks.json")["geometry"]["scalp"]
    for key in keys:
        tested = result["geometry"][key]
        # The two face controls can move the inside of the jaw bridge.
        # shape() already tests every pair on that bridge and the native mask.
        # Require the old clearance or more. The selection must match exactly.
        expected = original
        if key in ("headguard","allspan") and tested["minimumJawMm"]>=original["minimumJawMm"]:
            expected = dict(original,minimumJawMm=tested["minimumJawMm"])
        if tested!=expected:
            raise ValueError("Changed outline or jaw clearance for "+key)
    if result["fans"][pin["choice"]]["profiles"]["newSevere"]:
        raise ValueError("New severe normal misses")
    result["controls"] = dict(plane=score(0.),portrait=score(.34))
    return result,prior.publish(paper,profile,read(HERE/"shift-study.json"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true",help="Recompute all measurements from the pinned exports.")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--sections-only",action="store_true",help="Measure the signed sections alone.")
    mode.add_argument("--resume",action="store_true",help="Use the local sections from the same exports.")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    pin = read(base/PIN)
    if pin["choice"]!="safespan" or (args.check and args.resume):
        cli.error("Use the guarded selection and recompute sections when checking")
    methods = (*SURFACES,*LABELS)
    profile = read(base/SIGNED) if args.resume else measure(pin,methods)
    if profile["meshes"]!={k:pin["methods"][k]["mesh"] for k in methods}:
        raise ValueError("Different signed relief comparisons")
    if args.check:
        if profile!=read(HERE/SIGNED):
            raise ValueError("Different section measurements")
    else:
        atomic(base/SIGNED,encode(profile))
    if args.sections_only:
        return
    result,paper = audit(pin,profile,read(base/RESERVED))
    if args.check:
        if result!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different signed relief audit")
    else:
        atomic(base/FILE,encode(result))
        atomic(base/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])


if __name__=="__main__":
    main()
