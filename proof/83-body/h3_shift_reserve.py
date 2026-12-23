"""Rebuild on offsets 0 and 2, then open the other two depth observations."""
import argparse
import tempfile

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from h3_broad_reserve import baseline
from h3_shift_review import fit
from h3_patch_fit import window

PIN = "shift-reserve.json"


def evaluate():
    def add(study,folder,check,held):
        mesh,marks,export = baseline(study,folder,check,"scalp")
        start = fit.region(study,mesh)
        for key in fit.METHODS:
            export(key,*fit.solve(study,mesh,marks,start,key))
        return {"crop_"+k:held&window(held.shape,b) for k,(_,_,b) in study.fields.items()}

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
    original = replay.read(replay.HERE/reserve.PIN)
    old = replay.read(replay.HERE/"scalp-reserve.json")["methods"]
    out = {}
    for category in ("methods","controls"):
        table = result[category]
        out[category] = {k:{name:r.pop(name) for name in list(r) if name.startswith("crop_")}
                         for k,r in table.items()}
        for name in set(table)-set(original[category]):
            row = table.pop(name)
            if name not in fit.METHODS and row!=old[name]["surface"]:
                raise ValueError("A previous depth reserve changed")
            if name=="scalp" or name in fit.METHODS:
                out[category][name]["surface"] = row
            else:
                del out[category][name]
        for name in table:
            del out[category][name]
    if result!=original:
        raise ValueError("Changed the original two-offset replay")
    return out["methods"]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=replay.read(replay.HERE/PIN):
            raise ValueError("Different displacement measurements on the reserved pair")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
