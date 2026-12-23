"""Audit selected arcs on native colour crossings, reserved depths and reloaded planes."""
import argparse

import numpy as np

from h3_arc_review import fit, diagonal, control, read, HERE, front, atomic, encode, PIN, LABELS
from h3_arc_probe import native
from h3_tangent_audit import audit as previous, compare
from h3_front_observe import angle

FILE = "arc-checks.json"
MENU = "arc-study.json"


def audit(study,pin,reserve):
    check = previous(study,pin)
    _,old,support = control(study,"perimeter","perimeter")
    _,base,_ = control(study,"web","web")
    allowed = np.any(old.xyz!=base.xyz,axis=1)
    del base
    signal = fit.inspect(study)
    v,mask = study.trial.view,study.contact
    active = np.zeros(len(old.xyz),bool)
    active[:int(mask.sum())] = signal.weight[mask]>0.
    if active[allowed].any():
        raise ValueError("An arc touches the previous outline adjustment")
    measure = {key:native(study,signal.parts[key],old) for key in ("Left","Right")}
    y,x = np.nonzero(signal.weight>0.)
    mean = fit.repeated_depth(study.solver,v)
    outline = read(HERE/"perimeter-checks.json")["geometry"]["perimeter"]

    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        if key not in ("perimeter",*LABELS):
            return stats
        if not np.array_equal(mesh.faces,old.faces) or not np.array_equal(marks,support):
            raise ValueError("Changed faces or observation labels")
        moved = np.any(mesh.xyz!=old.xyz,axis=1)
        if (moved&~active).any() or np.any(hit[y,x]<0):
            raise ValueError("Unexpected change outside the selected arcs")
        for area in ("eyes","spots","regions"):
            if pin["methods"][key][area]!=pin["methods"]["perimeter"][area]:
                raise ValueError("Changed protected local measurements")
        mm = abs(mesh.xyz[active,2]-old.xyz[active,2])*1000.
        note = dict(shiftMm=np.percentile(mm,[50,95,100]).round(6).tolist(),
                    edited=int(moved.sum()),crossings=signal.crossings,
                    inherited=outline["moved"])
        if key!="perimeter":
            r = row["diagnostic"]["detail"]
            if (r["changed"]!=note["edited"] or r["selected"]!=len(x) or
                    r["shiftMm"]!=note["shiftMm"] or r["crossings"]!=signal.crossings or r["method"]!=key):
                raise ValueError("Different colour adjustment after export")
        n = fit.face_geometry(mesh.xyz,mesh.faces[hit[y,x]])[0]@v.camera.R.T
        ok = angle(n,v.normal[y,x])<=5.
        first = abs(height[y,x].astype(float)-v.z[y,x])<=.001
        repeated = abs(height[y,x].astype(float)-mean[y,x])<=.001
        note["rays"] = dict(count=len(y),normal=int(ok.sum()),depth=int(first.sum()),
                            repeat=int(repeated.sum()),both=int((first&ok).sum()),
                            common=int((first&repeated&ok).sum()))
        note["held"] = reserve["methods"][key]["strip"]
        note["slopes"] = {k:value[key] for k,value in reserve["slopes"].items()}
        axes = mesh.axes()
        note["native"] = {k:f(mesh,axes) for k,f in measure.items()}
        stats["arcs"] = note
        print(key,note["edited"],note["rays"],note["shiftMm"],flush=True)
        return stats
    return inspect,dict.fromkeys(("perimeter",*LABELS),allowed)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    inspect,inferred = audit(study,pin,read(base/"arc-reserve.json"))
    result,paper = compare(pin,study=study,refined=("cycle","corner","linear","tangent","perimeter",*LABELS),
                           adjacent=inspect,inferred=inferred)
    original = read(HERE/"perimeter-checks.json")["geometry"]["perimeter"]
    for name in ("perimeter",*LABELS):
        ref,trial = (result["fans"][k] for k in ("perimeter",name))
        if (result["geometry"][name]!=original or result["folds"][name]!=result["folds"]["perimeter"] or
                trial["blend"]!=ref["blend"]):
            raise ValueError("Changed the open boundary or a protected detail check")
    if args.check:
        if result!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different arc audit")
    else:
        atomic(front.DEST/FILE,encode(result))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
