"""Audit reopened underarms on common triangles in both camera-space predictions."""
import argparse

import numpy as np

from h3_grazing_review import fit,diagonal,control,read,HERE,front,atomic,encode,PIN,LABELS
from h3_jaw_fit import at
from h3_front_observe import angle
from h3_tangent_audit import audit as previous, compare

FILE = "grazing-checks.json"
MENU = "grazing-study.json"


def difference(dirs,pairs):
    a,b = pairs.T
    return dirs[a]-dirs[b]


def inspect_pairs(target,crop,result,pairs):
    """Report angles across each interior edge. Preserve signs on the fold test."""
    a,b = pairs.T
    if not len(a):
        raise ValueError("Missing steep edge pairs")
    def turn(field):
        return angle(field[a],field[b])
    first,other,actual = map(turn,(target,crop,result))
    extra = actual-np.maximum(first,other)
    # A well-supported bend needs similar changes in both magnitude and
    # orientation. A small angle between the two absolute normals is
    # insufficient by itself.
    def error(field):
        return np.rad2deg(np.linalg.norm(difference(field-crop,pairs),axis=1))
    repeated = (first>2.)&(other>2.)&(error(target)<=2.)
    kept = repeated&(error(result)<=2.)
    return dict(pairs=len(pairs),large=int((extra>5.).sum()),p99=round(float(np.percentile(extra,99)),4),
                repeated=int(repeated.sum()),kept=int(kept.sum()))


def probe(study,data):
    # This window was not supplied to either of the two patch fits. Use
    # its actual registered samples without a fitted angular correction.
    v,folder = study.trial.view,study.solver.folder
    box = read(folder/"fields.json")["regions"]["_crop"]["box"]
    x,y = np.rint(data.chart[data.vertices,:2]).astype(int).T
    with np.load(folder/"fields.npz",allow_pickle=False) as raw:
        values = at(raw["normal_crop"],x,y,shape=v.z.shape,box=box).reshape(-1,3)
    crop = np.zeros_like(data.target)
    ok = data.measured
    crop[ok] = fit.unit(fit.unit(values[data.triangles[ok]].astype(float)).mean(axis=1))
    pairs = fit.dihedral.adjacent(data.triangles)
    left,right = pairs.T
    where = data.chart[data.vertices,:2][data.triangles].mean(axis=1)
    u,t = np.rint(where).astype(int).T
    valid = ok&(data.target[:,2]<.55)
    probes = {}
    for key,window in zip(("left","right"),fit.windows(v.z.shape,study.photo.joints)):
        keep = valid&window[t,u]
        use = pairs[keep[left]&keep[right]]
        if not len(use):
            raise ValueError("Missing side")
        probes[key] = keep,use
    def measure(direction):
        result = direction[data.index]
        checks = {}
        for key,(keep,use) in probes.items():
            local = inspect_pairs(data.target,crop,result,use)
            for name,field in (("normal",data.target),("torso",crop)):
                degrees = angle(result[keep],field[keep])
                local[name] = dict(within=int((degrees<=5.).sum()),
                    median=round(float(np.median(degrees)),5),p95=round(float(np.percentile(degrees,95)),5))
            local["count"] = int(keep.sum())
            missing = keep&~data.paired[data.triangles].all(axis=1)
            if not missing.any():
                raise ValueError("No direction-only planes to test")
            err = angle(result[missing],crop[missing])
            local["unpaired"] = dict(count=int(missing.sum()),within=int((err<=5.).sum()),
                median=round(float(np.median(err)),5),p95=round(float(np.percentile(err,95)),5))
            checks[key] = local
        return checks
    return measure


def audit(study,pin):
    check = previous(study,pin)
    _,broad,support = control(study,"tangent","tangent")
    data = fit.patch(study,broad)
    measure = probe(study,data)
    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        if key in ("tangent",*LABELS):
            if (not np.array_equal(mesh.faces,broad.faces) or not np.array_equal(marks,support)
                    or not np.array_equal(mesh.xyz[~data.active],broad.xyz[~data.active])):
                raise ValueError("Movement outside the steep faces")
            normals = fit.face_geometry(mesh.xyz,mesh.faces)[0] @ study.trial.view.camera.R.T
            stats["underarms"] = measure(normals)
        if key in LABELS:
            moved = int(np.any(mesh.xyz!=broad.xyz,axis=1).sum())
            info = row["diagnostic"]["detail"]
            mask = data.active.copy()
            free = data.vertices[~data.paired]
            if key=="shared":
                mask[free] = False
            if (not np.array_equal(mesh.xyz[~mask],broad.xyz[~mask]) or
                    int(mask[free].sum())!=info["unpaired"] or
                    moved!=info["changed"] or int(mask.sum())!=info["selected"] or
                    info["method"]!=key):
                raise ValueError("Different adjustment on export")
            for name in ("eyes","spots","regions","edges"):
                if pin["methods"][key][name]!=pin["methods"]["tangent"][name]:
                    raise ValueError("Changed a protected feature")
            stats["adjustment"] = dict(selected=int(mask.sum()),changed=moved,
                unpaired=int(mask[free].sum()),
                shiftMm=np.percentile(np.abs(mesh.xyz[mask,2]-broad.xyz[mask,2])*1000,
                                      [50,95,100]).round(6).tolist())
        return stats
    return inspect


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    measurements,paper = compare(pin,study=study,refined=("cycle","corner","linear","tangent",*LABELS),
                                 adjacent=audit(study,pin))
    for k in LABELS:
        if measurements["fans"][k]["blend"]!=measurements["fans"]["tangent"]["blend"]:
            raise ValueError("Local detail changed")
    if args.check:
        if measurements!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different underarm tests")
    else:
        atomic(front.DEST/FILE,encode(measurements))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
