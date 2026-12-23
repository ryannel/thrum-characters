"""Check the hand outline against a different pair of depth predictions."""
import argparse
import tempfile

import numpy as np

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from h3_perimeter_review import fit, LABELS
from h3_broad_reserve import baseline

PIN = "perimeter-reserve.json"


def evaluate():
    out = {}
    def add(study,folder,check,held):
        v,mask = study.trial.view,study.contact
        mesh,labels,export = baseline(study,folder,check,"web")
        hands = fit.region(study,mesh,labels)
        for key in LABELS:
            export(key,*fit.solve(study,mesh,labels,hands,key))
        near = np.zeros(len(mesh.xyz),bool)
        for hand in hands:
            near[hand.ids] = True
        nearby = np.zeros_like(held)
        nearby[mask] = near[:int(mask.sum())]
        nearby &= v.valid
        # Apply the same independent block split right up to the edge.
        rows,cols = np.ogrid[:v.z.shape[0],:v.z.shape[1]]
        separate = (cols//96+rows//96)%2==1
        if np.any(held&~separate) or v.z.shape!=tuple(2*np.array(study.solver.standard.z.shape)):
            raise ValueError("Check calibration block alignment")
        return dict(boundary=separate&nearby,nearby=nearby)

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
    original = replay.read(replay.HERE/reserve.PIN)
    old = replay.read(replay.HERE/"web-reserve.json")
    for category in ("methods","controls"):
        table = result[category]
        out[category] = {k:{name:r.pop(name) for name in ("boundary","nearby")} for k,r in table.items()}
        for name in ("protect","adaptive","inset","shared","web",*LABELS):
            if name in table:
                out[category][name]["surface"] = table.pop(name)
    if result!=original or any(out["methods"][k]["surface"]!=old["methods"][k]["surface"]
                               for k in ("protect","adaptive","inset","shared","web")):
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
