"""Check the head adjustment on a reconstruction without offsets 1 and 3."""
import argparse
import tempfile

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from h3_broad_reserve import baseline
import h3_patch_fit as fit

PIN = "patch-reserve.json"


def evaluate():
    labels = ("faceWindow","feetWindow","handWindow")
    def add(study,folder,check,held):
        mesh,marks,export = baseline(study,folder,check,"arcs")
        regions = fit.region(study,mesh)
        for key in fit.METHODS:
            export(key,*fit.solve(study,mesh,marks,regions,key))
        # Same active samples for every method, with all earlier fits rebuilt.
        areas = regions[1]
        return dict(zip(labels,(held&group for group in
                    (areas["head"]>0.,(areas["foot0"]+areas["foot1"])>0.,
                     (areas["hand0"]+areas["hand1"])>0.)),strict=True))

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
    original = replay.read(replay.HERE/reserve.PIN)
    old = replay.read(replay.HERE/"arc-reserve.json")
    stages = ("protect","adaptive","inset","shared","web","perimeter","arcs")
    out = {}
    for category in ("methods","controls"):
        table = result[category]
        out[category] = {k:{name:r.pop(name) for name in labels} for k,r in table.items()}
        for name in (*stages,*fit.METHODS):
            if name in table:
                out[category][name]["surface"] = table.pop(name)
    if (result!=original or
            any(out["methods"][k]["surface"]!=old["methods"][k]["surface"] for k in stages)):
        raise ValueError("A reserved-depth control changed")
    for name in ("arcs",*fit.METHODS):
        print(name,out["methods"][name]["faceWindow"],flush=True)
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=replay.read(replay.HERE/PIN):
            raise ValueError("Different patch result on reserved depths")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
