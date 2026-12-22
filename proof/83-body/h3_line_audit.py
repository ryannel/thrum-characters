"""Cross-check measured folds and quiet regions in five reserved windows."""
import argparse

import numpy as np

from h3_line_review import experiment, PIN, LABELS
from h3_edge_audit import compare, read, HERE, front, atomic, encode, SIZE, prepare
from h3_review_detail import crop_camera, raster_camera

FILE = "line-checks.json"
MENU = "line-study.json"


def signature(field, y, x):
    """Remove a linear change across each chord on the held crop grid."""
    a = (field[y,x+3]-field[y,x-3])-.5*(field[y,x+6]-field[y,x-6])
    b = (field[y+3,x]-field[y-3,x])-.5*(field[y+6,x]-field[y-6,x])
    return np.degrees(np.column_stack([a,b]).astype(float))


def changes(first, second, pred, held):
    """Evaluate small turns confirmed in two windows and nearby quiet areas.

    Every centre and all eight endpoints are inside a held block. Choose
    the populations once from measured maps. Report missing independently.
    """
    if (held.ndim!=2 or held.dtype!=bool or not held.any() or
            any(t.shape!=held.shape+(3,) for t in (first,second,pred))):
        raise ValueError("Check registered crop and held mask")
    y,x = np.nonzero(held)
    if min(y.min(),x.min(),len(held)-1-y.max(),held.shape[1]-1-x.max())<6:
        raise ValueError("Insufficient sampling margin")
    a,b,p = [signature(field,y,x) for field in (first,second,pred)]
    if not all(np.isfinite(t).all() for t in (a,b,p)):
        raise ValueError("Missing or non-finite held direction")
    def norm(v):
        return np.linalg.norm(v,axis=1)
    u,v = norm(a),norm(b)
    cosine = np.einsum("ij,ij->i",a,b)/np.maximum(u*v,1.e-10)
    repeat = (np.minimum(u,v)>=2.)&(np.maximum(u,v)<=2.*np.minimum(u,v))&(cosine>=.8)
    quiet = np.maximum(u,v)<=.5
    ok = np.linalg.norm(pred,axis=2)>.8
    seen = ok[y,x].copy()
    for i in (-6,-3,3,6):
        seen &= ok[y+i,x]&ok[y,x+i]
    def group(group):
        valid = group&seen
        if not valid.any():
            raise ValueError("No visible validation centres")
        delta = norm(p[valid]-b[valid])
        return dict(count=int(group.sum()),seen=int(valid.sum()),
                    median=round(float(np.median(delta)),5),
                    p90=round(float(np.percentile(delta,90)),5),
                    within2=int((delta<=2.).sum()))
    result = group(repeat)
    use = repeat&seen
    result.update(projection=round(float(np.sum(p[use]*b[use])/np.sum(b[use]*b[use])),5))
    return dict(repeated=result,quiet=group(quiet))


def comparisons(study):
    with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        tests = {name:prepare(study.solver.folder,data,study.plan,name) for name in study.fields}

    def check(row,mesh,normals,hand):
        metrics = {}
        for name,t in tests.items():
            prediction = hand
            if name!="hand0":
                camera = crop_camera(row["frames"][0],SIZE,t.box,t.mask.shape)
                hit,_,_ = raster_camera(camera,camera.project(mesh.xyz),mesh.faces,*t.mask.shape[::-1])
                prediction = np.where((hit>=0)[...,None],normals[hit],0.)
            metrics[name] = changes(study.fields[name][0],t.adjusted,prediction,t.inner)
        return metrics
    return check


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = experiment()
    measurements,paper = compare(read(base/PIN),study=study,refined=tuple(LABELS),regions=comparisons(study))
    if args.check:
        if measurements!=read(base/FILE) or paper!=read(base/MENU):
            raise ValueError("Registered comparison changed")
    else:
        atomic(base/FILE,encode(measurements))
        atomic(base/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
