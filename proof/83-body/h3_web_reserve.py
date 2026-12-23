"""Check finger contacts against a different pair of depth predictions."""
import argparse
import tempfile

import numpy as np

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from h3_web_review import fit, LABELS
from h3_broad_reserve import baseline

PIN = "web-reserve.json"


def evaluate():
    out = {}
    def add(study,folder,check,held):
        v,mask = study.trial.view,study.contact
        mesh,labels,export = baseline(study,folder,check,"shared")
        for key in LABELS:
            export(key,*fit.solve(study,mesh,labels,key))
        lines = [line for line,_ in study.paths]
        y,x = np.nonzero(mask&v.valid)
        nearby = np.zeros_like(held)
        nearby[y,x] = fit.distance(lines,np.column_stack((x,y)))<7.
        # Apply the same independent block split right up to the edge.
        rows,cols = np.ogrid[:v.z.shape[0],:v.z.shape[1]]
        separate = (cols//96+rows//96)%2==1
        if np.any(held&~separate) or v.z.shape!=tuple(2*np.array(study.solver.standard.z.shape)):
            raise ValueError("Check calibration block alignment")
        return dict(fingers=separate&nearby,nearby=nearby)

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
    original = replay.read(replay.HERE/reserve.PIN)
    old = replay.read(replay.HERE/"broad-reserve.json")
    for category in ("methods","controls"):
        table = result[category]
        out[category] = {k:{name:r.pop(name) for name in ("fingers","nearby")} for k,r in table.items()}
        for name in ("protect","adaptive","inset","shared",*LABELS):
            if name in table:
                out[category][name]["surface"] = table.pop(name)
    if result!=original or any(out["methods"][k]["surface"]!=old["methods"][k]["surface"]
                               for k in ("protect","adaptive","inset","shared")):
        raise ValueError("A reserved-depth control changed")
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=replay.read(replay.HERE/PIN):
            raise ValueError("Different hand result on reserved depths")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
