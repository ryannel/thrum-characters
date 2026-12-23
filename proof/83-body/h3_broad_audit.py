"""Count axial and angular agreement after reloading each displaced front."""
import argparse

import numpy as np

from h3_broad_review import fit,diagonal,control,read,HERE,front,atomic,encode,PIN,LABELS
from h3_front_observe import angle
from h3_tangent_audit import audit as previous, compare, face_geometry
from h3_balance_checks import ripple

FILE = "broad-checks.json"
MENU = "broad-study.json"


def agreement(d1,d2,degrees):
    if (degrees.ndim!=1 or not len(degrees) or any(t.shape!=degrees.shape or
            not np.isfinite(t).all() for t in (d1,d2,degrees)) or
            np.any(degrees<0.) or np.any(degrees>180.)):
        raise ValueError("Check body residuals")
    ok = degrees<=5.
    first,mean = np.abs(d1)<=.001,np.abs(d2)<=.001
    tests = dict(normal=ok,first=first,mean=mean,both=first&ok,
                 repeated=mean&ok,joint=first&mean&ok)
    def stats(x):
        return np.percentile(np.abs(x),[50,95,99,100]).round(6).tolist()
    return dict(count=len(ok),**{k:int(t.sum()) for k,t in tests.items()},
                degrees=stats(degrees),firstMm=stats(d1*1000.),meanMm=stats(d2*1000.))


def audit(study,pin,reserved):
    check = previous(study,pin)
    _,old,support = control(study,"chin","inset")
    v,mask = study.trial.view,study.contact
    mean = fit.repeated_depth(study.solver,v)
    _,active = fit.region(study,old)
    chosen = np.zeros_like(mask)
    chosen[mask] = active[:int(mask.sum())]
    y,x = np.nonzero(chosen)
    region = old.faces[active[old.faces].any(axis=1)]
    ids,inv = np.unique(region,return_inverse=True)
    faces = inv.reshape(-1,3)
    free = active[ids]
    normals = v.normal[mask][ids].astype(float)
    normals /= np.linalg.norm(normals,axis=1,keepdims=True)
    before = face_geometry(old.xyz,region)[0]
    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        if key not in ("inset",*LABELS):
            return stats
        if (not np.array_equal(mesh.faces,old.faces) or not np.array_equal(marks,support)
                or not np.array_equal(mesh.xyz[~active],old.xyz[~active])):
            raise ValueError("A displacement changed support, topology or fixed vertices")
        shift = np.any(mesh.xyz!=old.xyz,axis=1)
        if key!="inset":
            diag = row["diagnostic"]["detail"]
            if int(shift.sum())!=diag["changed"] or int(free.sum())!=diag["active"]:
                raise ValueError("A displacement changed during export")
        after = face_geometry(mesh.xyz,region)[0]
        lo,_ = fit.fan.bounds(faces,normals,after@v.camera.R.T)
        if not np.isfinite(lo[free]).all() or int(free.sum())!=len(y):
            raise ValueError("Missing incident planes")
        worst = np.rad2deg(np.arccos(lo[free].clip(-1.,1.)))
        direction = face_geometry(mesh.xyz,mesh.faces[hit[y,x]])[0]@v.camera.R.T
        front_angle = angle(direction,v.normal[y,x])
        pred = height[y,x].astype(float)
        d1,d2 = pred-v.z[y,x],pred-mean[y,x]
        change = angle(before,after)
        stats["broad"] = dict(visible=agreement(d1,d2,front_angle),all=agreement(d1,d2,worst),
                              planes=len(before),changed=int(shift.sum()),
                              turn=np.percentile(change,[50,95,99,100]).round(6).tolist(),
                              band=ripple(height,chosen),whole=ripple(height,v.valid&mask))
        held = reserved["methods"][key]["surface"]
        if held["feet"]!=reserved["methods"]["inset"]["surface"]["feet"]:
            raise ValueError("A broad adjustment reached the foot test")
        stats["broad"]["blocks"] = held["blocks"]
        if key=="inset":
            stats["broad"]["origin"] = reserved["origin"]
        return stats
    return inspect


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    measured,paper = compare(pin,study=study,refined=("cycle","corner","linear","tangent","inset",*LABELS),
                             adjacent=audit(study,pin,read(base/"broad-reserve.json")))
    for k in LABELS:
        ref = measured["fans"]["inset"]
        new = measured["fans"][k]
        if new["blend"]!=ref["blend"] or new["directions"]!=ref["directions"]:
            raise ValueError("A registered detail observation changed")
    if args.check:
        if measured!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different body displacement audit")
    else:
        atomic(front.DEST/FILE,encode(measured))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
