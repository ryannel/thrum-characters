"""Hide two depth offsets before locating the jaw and solving below it."""
import argparse
import tempfile

import numpy as np

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from h3_neck_review import fit, LABELS

PIN = "neck-reserve.json"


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
        data = fit.patch(study,mesh)
        for key in LABELS:
            result = fit.solve(study,mesh,labels,data,key)
            trial,_ = check(key,*result)
            replay.contact.files.verify(fitted,trial,result[2])
        x,y = np.rint(data.chart[data.valid,:2]).astype(int).T
        nearby = np.zeros_like(held)
        nearby[y,x] = True
        if not v.valid[nearby].all():
            raise ValueError("Missing depth at a measured corner")
        return dict(lower=held&nearby,nearby=nearby)

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
    original = replay.read(replay.HERE/reserve.PIN)
    old = replay.read(replay.HERE/"grazing-reserve.json")
    for category in ("methods","controls"):
        table = result[category]
        out[category] = {k:{name:r.pop(name) for name in ("lower","nearby")} for k,r in table.items()}
        for name in ("protect",*LABELS):
            if name in table:
                out[category][name]["surface"] = table.pop(name)
    if result!=original or out["methods"]["protect"]["surface"]!=old["methods"]["protect"]["surface"]:
        raise ValueError("A reserved-depth control changed")
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=replay.read(replay.HERE/PIN):
            raise ValueError("Different neck result on reserved depths")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
