"""Check the crown on a reconstruction without offsets 1 and 3."""
import argparse
import tempfile

import numpy as np

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from h3_broad_reserve import baseline
import h3_scalp_fit as fit

PIN = "scalp-reserve.json"


def evaluate():
    labels = ("crown","free","left","right")
    def add(study,folder,check,held):
        mesh,marks,export = baseline(study,folder,check,"opening")
        region = fit.region(study,mesh,marks)
        for key in fit.METHODS:
            export(key,*fit.solve(study,mesh,marks,region,key))
        # The usual ten-pitch erosion would remove this entire region.
        v = study.trial.view
        eligible = study.contact&v.valid
        y,x = np.ogrid[:eligible.shape[0],:eligible.shape[1]]
        odd = eligible&((x//96+y//96)%2==1)
        def select(w):
            area = np.zeros_like(held)
            u,t = np.rint(region.chart[w&region.observed,:2]).astype(int).T
            area[t,u] = True
            return area&odd
        left = region.chart[:,0]<eligible.shape[1]/2.
        return dict(crown=select(region.active),free=select(fit.movable(region)),
                    left=select(region.active&left),right=select(region.active&~left))

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
    original = replay.read(replay.HERE/reserve.PIN)
    old = replay.read(replay.HERE/"opening-reserve.json")
    stages = ("protect","adaptive","inset","shared","web","perimeter","arcs","headrange","opening")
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
    for name in ("opening",*fit.METHODS):
        print(name,out["methods"][name]["crown"],flush=True)
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=replay.read(replay.HERE/PIN):
            raise ValueError("Different crown result on reserved depths")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
