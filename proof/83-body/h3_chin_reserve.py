"""Check the chin against a different pair of depth predictions."""
import argparse
import tempfile

import numpy as np

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from h3_chin_review import fit, LABELS

PIN = "chin-reserve.json"


def evaluate():
    out = {}
    def add(study,folder,check,held):
        v,mask = study.trial.view,study.contact
        fitted = replay.front.geometry(v,mask,int((v.valid&~mask).sum()))
        source,marks = replay.Surface.reload(folder/"tangent.glb")
        steep = replay.steep
        previous = steep.solve(study,source,marks,steep.patch(study,source),"protect")
        mesh,labels = check("protect",*previous)
        replay.contact.files.verify(fitted,mesh,previous[2])
        neck = replay.neck
        result = neck.solve(study,mesh,labels,neck.patch(study,mesh),"adaptive")
        mesh,labels = check("adaptive",*result)
        replay.contact.files.verify(fitted,mesh,result[2])
        bounds = tuple(len(replay.Surface.reload(folder/(k+".glb"))[0].xyz) for k in ("paired","follow"))
        curve = fit.inputs(study)[-1]
        for key in LABELS:
            result = fit.solve(study,mesh,labels,bounds,key)
            trial,_ = check(key,*result)
            replay.contact.files.verify(fitted,trial,result[2])
        y,x = np.nonzero(mask&v.valid)
        nearby = np.zeros_like(held)
        nearby[y,x] = curve.distance(x,y)<10.
        # The standard ten-pixel interior excludes this edge entirely.
        # Keep the same alternating blocks used for validation, and report
        # this separate near-edge sample without the distance filter.
        rows,cols = np.ogrid[:v.z.shape[0],:v.z.shape[1]]
        separate = (cols//96+rows//96)%2==1
        if np.any(held&~separate) or v.z.shape!=tuple(2*np.array(study.solver.standard.z.shape)):
            raise ValueError("Check calibration block alignment")
        return dict(jaw=separate&nearby,nearby=nearby)

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
    original = replay.read(replay.HERE/reserve.PIN)
    old = replay.read(replay.HERE/"neck-reserve.json")
    for category in ("methods","controls"):
        table = result[category]
        out[category] = {k:{name:r.pop(name) for name in ("jaw","nearby")} for k,r in table.items()}
        for name in ("protect","adaptive",*LABELS):
            if name in table:
                out[category][name]["surface"] = table.pop(name)
    if result!=original or any(out["methods"][k]["surface"]!=old["methods"][k]["surface"]
                               for k in ("protect","adaptive")):
        raise ValueError("A reserved-depth control changed")
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=replay.read(replay.HERE/PIN):
            raise ValueError("Different chin result on reserved depths")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
