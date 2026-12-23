"""Rebuild from even offsets only, including the camera. Then open the odd pair."""
import argparse
import tempfile

import h3_depth_reserve as reserve
from h3_broad_reserve import baseline
from h3_depth_reserve import replay
from h3_patch_fit import window
import h3_banks_fit as fit

PIN = "banks-reserve.json"


def evaluate():
    def add(study, folder, check, held):
        mesh, marks, export = baseline(study,folder,check,"joint")
        span = tuple(len(replay.Surface.reload(folder/(k+".glb"))[0].xyz) for k in ("paired","follow"))
        for key in fit.TRIALS:
            export(key,*fit.solve(study,mesh,marks,span,key))
        return {"crop_"+k:held&window(held.shape,b) for k,(_,_,b) in study.fields.items()}

    root = replay.front.DEST
    root.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        result = reserve.compare(work,also=add)
    previous = replay.read(replay.HERE/"joint-reserve.json")["methods"]
    out = {}
    for name in ("joint",*fit.TRIALS):
        row = result["methods"][name]
        crops = {k:v for k,v in row.items() if k.startswith("crop_")}
        out[name] = dict(crops,surface={k:v for k,v in row.items() if k not in crops})
    if out["joint"] != previous["joint"]:
        raise ValueError("The previous two-offset surface or its reserved scores changed")
    return dict(photo=result["photo"],samples=result["samples"],train=result["train"],
                test=result["test"],camera=result["camera"],methods=out)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured != replay.read(replay.HERE/PIN):
            raise ValueError("Changed independent offset test")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
