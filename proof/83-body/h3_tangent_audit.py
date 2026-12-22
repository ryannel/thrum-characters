"""Check for secondary folds at the boundaries of registered detail."""
import argparse

import numpy as np

from h3_tangent_review import diagonal, PIN, LABELS, control, line, read, HERE, front, atomic, encode
from h3_edge_audit import compare, face_geometry, prepare, SIZE
from h3_line_audit import signature, changes, crop_camera, raster_camera
from h3_diagonal_audit import audit as previous

FILE = "tangent-checks.json"
MENU = "tangent-study.json"


def excess(first, wider, pred, select):
    """Residual turn beyond the larger prediction on the same pair of chords."""
    shape = select.shape
    if (select.ndim!=2 or select.dtype!=bool or not select.any() or
            any(t.shape!=shape+(3,) for t in (first,wider,pred))):
        raise ValueError("Check fold measurements")
    y,x = np.nonzero(select)
    if min(y.min(),x.min(),len(select)-1-y.max(),shape[1]-1-x.max())<6:
        raise ValueError("Missing fold margin")
    def covered(a):
        return np.linalg.norm(a,axis=-1)>.8
    valid = covered(pred[y,x])
    for off in (-6,-3,3,6):
        valid &= covered(pred[y+off,x])&covered(pred[y,x+off])
        for a in (first,wider):
            if not (covered(a[y+off,x])&covered(a[y,x+off])).all():
                raise ValueError("Missing target on a chord")
    if not valid.any():
        raise ValueError("No visible centre")
    def turn(field):
        return np.linalg.norm(signature(field,y[valid],x[valid]),axis=1)
    target = np.maximum(turn(first),turn(wider))
    gap = turn(pred)-target
    if not np.isfinite(gap).all():
        raise ValueError("Invalid change of direction")
    return dict(count=len(y),seen=int(valid.sum()),large=int((gap>5).sum()),
                slight=int(((gap>2)&(target<2)).sum()),p99=round(float(np.percentile(gap,99)),4))


def audit(study,pin):
    check = previous(study,pin)
    _,broad,support = control(study,"diagonal","corner")
    v = study.trial.view
    with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        tests = {name:prepare(study.solver.folder,data,study.plan,name) for name in study.fields}
    gates = {k:line.lines.confidence(n,np.linalg.norm(n,axis=2)>.8)
             for k,(n,_,_) in study.fields.items()}

    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        if key in LABELS:
            if not np.array_equal(mesh.faces,broad.faces) or not np.array_equal(marks,support):
                raise ValueError("Different triangles or observation flags")
            moved = (mesh.xyz!=broad.xyz).any(axis=1)
            note = row["diagnostic"]["detail"]
            if int(moved.sum())!=note["edited"] or int((~moved).sum())!=note["fixed"]:
                raise ValueError("Unexpected edit under float32 export")
            stats["changed"] = int(moved.sum())
        normals = face_geometry(mesh.xyz,mesh.faces)[0] @ v.camera.R.T
        local = {}
        for name,t in tests.items():
            cam = crop_camera(row["frames"][0],SIZE,t.box,t.mask.shape)
            ids,_,_ = raster_camera(cam,cam.project(mesh.xyz),mesh.faces,*t.mask.shape[::-1])
            pred = np.where((ids>=0)[...,None],normals[ids],0.)
            tight = study.fields[name][0]
            m = changes(tight,t.adjusted,pred,t.inner)
            w = gates[name]
            m["transition"] = excess(tight,t.adjusted,pred,t.inner&(w>.001)&(w<.999))
            if name=="head":
                # Fixed window below the nose in the original tight crop. Selected
                # by inspecting the earlier surface. It includes training blocks.
                patch = np.zeros_like(w,dtype=bool)
                patch[540:581,323:464] = True
                m["nose"] = excess(tight,t.adjusted,pred,patch)
            local[name] = m
        stats["blend"] = local
        return stats
    return inspect


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    measurements,paper = compare(pin,study=study,refined=("cycle","corner",*LABELS),
                                 adjacent=audit(study,pin))
    if args.check:
        if measurements!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Registered comparison changed")
    else:
        atomic(front.DEST/FILE,encode(measurements))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
