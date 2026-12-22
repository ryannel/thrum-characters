"""A short front-only review from the sealed, one-photo comparisons.

The same-camera scores remain tied to each original GLB. The wider normal
windows are separate, withheld re-estimates of the same photograph. Stored
measurements are for display only. Nothing here changes a vertex or a lock.
"""
import argparse
from pathlib import Path
import math

import h3_front_branch as branch
import h3_transfer_audit as audit
from h3_front_observe import front, read, HERE, RUN, digest, atomic, encode
from h3_front_transfer import range_field

PIN=HERE/"front-selection.json"

# Label the operation that changes in each comparison. The first is a
# reproduction of step one of the ten-step study. These are alternatives.
CHOICES={
    "previous":("margin","First hollow",
        "Original front estimate. Inspect the eyelid and fingertips. Small dents line up with dark marks on the face."),
    "whole":("margin","Whole frame",
        "Four readings of the same depth rays reduce diagonal ridges. Full-frame normals lose some finger and lid detail."),
    "three":("margin","Face + hands",
        "Three windows from this photo restore local turns. The wider windows check them. The arms still bridge the torso."),
    "bounded":("creases","Eyelids",
        "A denser face limits the change from local normals. Two arm edges are open. Check the lid margin and the arm from a slight angle."),
    "folds":("folds","Overlaps",
        "Fit directions along both arms. Leave two more edges open at the chest. These help at overlaps, but the views underneath are unknown.")
}
REGIONS=("head","hand0","hand1")


def members():
    """Only import named builds that change the present decision."""
    study=None
    methods={}
    for name,(group,label,note) in CHOICES.items():
        pin=read(HERE/("front-"+group+".json"))["review"]
        report=branch.read_build(branch.BANK,pin["report"])
        part=report["front"]
        if (pin["archive"]!=branch.prior.ARCHIVE or part["archive"]!=pin["archive"]
                or part["choice"]!=pin["run"] or name not in part["order"]):
            raise ValueError("Check front report")
        if study is None:
            study=report
        elif (study["subject"]!=report["subject"] or study["studies"]!=report["studies"]
                or part["methods"]["previous"]!=study["front"]["methods"]["previous"]
                or part["sensors"]!=study["front"]["sensors"]):
            raise ValueError("Different front controls")
        methods[name]=dict(part["methods"][name],label=label,note=note)
    return study,methods


def window(row):
    """Retain the unaligned score, misses and magnitude of the fitted rotation."""
    wide=row["wide"]
    raw,fit=wide["raw"],wide["aligned"]
    if raw["count"]!=fit["count"] or raw["missing"]!=fit["missing"]:
        raise ValueError("Mismatched direction controls")
    return dict(count=raw["count"],missing=raw["missing"],raw=raw["within5"],
                aligned=fit["within5"],median=raw["median"],
                tilt=round(math.hypot(*wide["rotation"]),4),cosine=wide["chords"]["short"]["cosine"])


def compact(result):
    face=result["regions"]["head"]
    return dict(build=result["build"],mesh=result["glb"],
                regions={r:window(result["regions"][r]) for r in REGIONS},
                relief=face["spots"]["um"],lid=face["features"]["lid"]["turn"],
                range=result["corrected"]["depth"],missing=result["corrected"]["missing"])

def generate():
    prior,methods=members()
    v=front().view
    corrected,_=range_field(v)
    controls={}
    for name,item in methods.items():
        m=audit.evaluate(name,item,v,corrected)
        controls[name]=compact(m)
    sample=read(HERE/"front-sampling-maps.json")["review"]
    check=branch.read_build(branch.BANK,sample["report"])["front"]["sensors"]["residual"]
    if check!=dict(method="folds",build=methods["folds"]["build"]):
        raise ValueError("Check self test on same mesh")
    pin=branch.pack(prior,methods,"folds",consistency=controls,sampling=sample["report"])
    result=dict(review=pin,code=digest(Path(__file__)),rows=controls)
    print("Selected",pin,flush=True)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=generate()
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Different front selection")
        branch.verify(evidence["review"])
    else:
        atomic(RUN/PIN.name,encode(evidence))
