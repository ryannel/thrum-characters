"""Evaluate the broad body displacement against held axial predictions."""
import argparse
import tempfile
from pathlib import Path

import numpy as np

import h3_depth_reserve as reserve
import h3_range_origin as origin
from h3_depth_reserve import replay
from h3_broad_review import fit,LABELS

PIN = "broad-reserve.json"


def baseline(study,folder,check,through):
    source,marks = replay.Surface.reload(folder/"tangent.glb")
    span = tuple(len(replay.Surface.reload(folder/(k+".glb"))[0].xyz) for k in ("paired","follow"))
    v,mask = study.trial.view,study.contact
    fitted = replay.front.geometry(v,mask,int((v.valid&~mask).sum()))
    def export(key,*job):
        mesh,labels = check(key,*job)
        replay.contact.files.verify(fitted,mesh,job[2])
        return mesh,labels
    mesh,labels,_ = replay.refine(study,export,source,marks,span,through)
    return mesh,labels,export


def evaluate():
    out = {}
    def add(study,folder,check,held):
        mesh,labels,export = baseline(study,folder,check,"inset")
        patch = fit.region(study,mesh)
        for key in LABELS:
            export(key,*fit.solve(study,mesh,labels,patch,key))
        selected = np.zeros_like(held)
        selected[study.contact] = patch[1][:int(study.contact.sum())]
        return dict(editable=held&selected,unchanged=held&~selected)

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
        out['origin'] = origin.check(Path(work),result)
    original = replay.read(replay.HERE/reserve.PIN)
    old = replay.read(replay.HERE/"chin-reserve.json")
    for category in ("methods","controls"):
        table = result[category]
        out[category] = {k:{name:r.pop(name) for name in ("editable","unchanged")} for k,r in table.items()}
        for name in ("protect","adaptive","inset",*LABELS):
            if name in table:
                out[category][name]["surface"] = table.pop(name)
    if result!=original or any(out["methods"][k]["surface"]!=old["methods"][k]["surface"]
                               for k in ("protect","adaptive","inset")):
        raise ValueError("A reserved-depth control changed")
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=replay.read(replay.HERE/PIN):
            raise ValueError("Different broad result on reserved depths")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
