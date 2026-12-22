"""Evaluate underarm edits after excluding two of the four depth offsets."""
import argparse
import tempfile

import numpy as np

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from h3_grazing_review import fit, LABELS

PIN = "grazing-reserve.json"


def evaluate():
    out = {}
    def add(study,folder,check,held):
        v,mask = study.trial.view,study.contact
        fitted = replay.front.geometry(v,mask,int((v.valid&~mask).sum()))
        source,marks = replay.Surface.reload(folder/"tangent.glb")
        data = fit.patch(study,source)
        for key in LABELS:
            result = fit.solve(study,source,marks,data,key)
            mesh,_ = check(key,*result)
            replay.contact.files.verify(fitted,mesh,result[2])
        selected = np.zeros_like(held)
        selected[mask] = data.active[:int(mask.sum())]
        out["paired"] = int((selected&v.valid).sum())
        out["unpaired"] = int((selected&~v.valid).sum())
        # The regular held test excludes points close to any missing range.
        # Also report all paired positions touched, including calibration
        # blocks. Only the first set separates calibration from evaluation.
        return dict(steep=held&selected,changed=selected&v.valid)

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
    original = replay.read(replay.HERE/reserve.PIN)
    for category in ("methods","controls"):
        table = result[category]
        out[category] = {k:{name:r.pop(name) for name in ("steep","changed")} for k,r in table.items()}
        for name in LABELS:
            if name in table:
                out[category][name]["surface"] = table.pop(name)
    if result!=original:
        raise ValueError("A reserved-depth control changed")
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=replay.read(replay.HERE/PIN):
            raise ValueError("Different results with the reserved depths")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
    for k in ("tangent",*LABELS):
        print(k,measured["methods"][k]["steep"])
