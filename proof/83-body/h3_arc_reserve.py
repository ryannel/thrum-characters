"""Fit the arcs on the even depth pair. Check direction and height on the odd pair."""
import argparse
import tempfile

import numpy as np

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from h3_arc_review import fit, LABELS
from h3_broad_reserve import baseline
from h3_front_observe import angle

PIN = "arc-reserve.json"


def evaluate():
    out = {}
    def add(study,folder,check,held):
        v = study.trial.view
        mesh,labels,export = baseline(study,folder,check,"perimeter")
        signal = fit.inspect(study)
        out["crossings"] = signal.crossings
        for key in LABELS:
            export(key,*fit.solve(study,mesh,labels,signal,key))
        # No odd observation, slope or calibration is available to the above code.
        with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as data:
            odd,test = reserve.registered(data,(1,3),study.solver,v.z.shape)
        out["test"] = test
        out["slopes"] = {}
        near = held&(signal.weight>0.)
        # Four chart steps span a full decoder cycle. Also test eight.
        for stride in (4,8):
            target,valid = fit.chords.secants(v.camera,odd,held,stride)
            active = valid&near
            if not active.any():
                raise ValueError("No complete withheld chord")
            locations = {}
            for k in ("perimeter",*LABELS):
                m,_ = replay.Surface.reload(folder/(k+".glb"))
                ids = v.render(m.xyz,m.faces)[0][active]
                if (ids<0).any():
                    raise ValueError("Missing hit on a reserved sample")
                planes = fit.face_geometry(m.xyz,m.faces[ids])[0]@v.camera.R.T
                error = angle(planes,target[active])
                locations[k] = dict(count=len(error),within=int((error<=5.).sum()),
                                    degrees=np.percentile(error,[50,90,99]).round(6).tolist())
            out["slopes"][str(stride)] = locations
        return dict(strip=near,strong=held&(signal.weight>=.95))

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
    original = replay.read(replay.HERE/reserve.PIN)
    old = replay.read(replay.HERE/"perimeter-reserve.json")
    stages = ("protect","adaptive","inset","shared","web","perimeter")
    for category in ("methods","controls"):
        table = result[category]
        out[category] = {k:{name:r.pop(name) for name in ("strip","strong")} for k,r in table.items()}
        for name in (*stages,*LABELS):
            if name in table:
                out[category][name]["surface"] = table.pop(name)
    if (result!=original or out["test"]!=result["test"] or
            any(out["methods"][k]["surface"]!=old["methods"][k]["surface"] for k in stages)):
        raise ValueError("A reserved-depth control changed")
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=replay.read(replay.HERE/PIN):
            raise ValueError("Different colour arc result on reserved depths")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
