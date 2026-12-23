"""Repeat the detailed fit with only two depth offsets before scoring the other pair."""
import argparse
import tempfile

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from h3_broad_reserve import baseline
from h3_relief_review import fit
from h3_patch_fit import window

PIN = "profile-reserve.json"


def evaluate():
    def add(study,folder,check,held):
        mesh,marks,export = baseline(study,folder,check,"guardedshift")
        for key in fit.METHODS:
            export(key,*fit.solve(study,mesh,marks,key))
        return {"crop_"+k:held&window(held.shape,b) for k,(_,_,b) in study.fields.items()}

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
    original = replay.read(replay.HERE/reserve.PIN)
    old = replay.read(replay.HERE/"shift-reserve.json")
    out = {}
    for category in ("methods","controls"):
        table = result[category]
        for name in list(table):
            row = table[name]
            crops = {k:row.pop(k) for k in list(row) if k.startswith("crop_")}
            if name in original[category]:
                continue
            table.pop(name)
            if name in ("guardedshift",*fit.METHODS):
                out[name] = dict(crops,surface=row)
    if result!=original or out["guardedshift"]!=old["guardedshift"]:
        raise ValueError("Changed the two-offset replay or its measured control")
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=replay.read(replay.HERE/PIN):
            raise ValueError("Different signed relief on reserved ranges")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
