"""Rebuild the entire front before showing it the two odd depth offsets."""
import argparse
import hashlib
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage

import h3_capture_fit as fit
import h3_hollow as replay
from h3_balance_checks import ripple

PIN = "depth-reserve.json"


def separate(data):
    """Use only the even estimates in all four legacy input slots.

    Each estimate votes twice, so the existing double-precision mean is
    exactly the same as the two-sample mean, also for the camera fit.
    """
    restricted = {k:v for k,v in data.items() if k not in ("pointmap1","pointmap3")}
    try:
        for i in (0,2):
            restricted[f"pointmap{i+1}"] = restricted[f"pointmap{i}"]
    except KeyError as e:
        raise ValueError("Both even phases are required") from e
    return restricted


def restrict(solver,plan,token):
    selected = separate(solver.data)
    # Construct a new solver to exclude stale cached properties and crop state.
    trial = fit.OneFrame(solver.spec,plan,selected)
    key = hashlib.sha256((token+"|training=0,2").encode()).hexdigest()
    return trial,key


def registered(data,indices,solver,shape):
    z = fit.combine([data[f"pointmap{i}"] for i in indices])[...,2]
    (k,b),held = fit.register(z,solver.standard)
    return (fit.resize(z,shape).astype(float)*k+b).astype("f"),dict(
        offsets=list(indices),scale=round(float(k),10),origin=round(float(b),10),held=held)


def regions(valid,mask,first,train):
    """Use blocks outside calibration. Also isolate points where the inputs conflict."""
    if (valid.ndim!=2 or valid.dtype!=bool or mask.dtype!=bool or
            any(t.shape!=valid.shape for t in (mask,first,train)) or
            not np.isfinite(first[valid]).all() or not np.isfinite(train[valid]).all()):
        raise ValueError("Check projection or measurements")
    y,x = np.ogrid[:len(mask),:mask.shape[1]]
    held = (ndimage.distance_transform_edt(valid)>10)&((x//96+y//96)%2==1)
    if (held&~mask).any() or not held.any():
        raise ValueError("Changed the tested rays")
    gap = np.abs(first.astype(float)-train)>2.*float(np.nextafter(np.float32(.001),np.float32(np.inf)))
    return dict(blocks=held,conflict=held&gap,head=held&(y<350),feet=held&(y>1800),
                sides=held&((x<275)|(x>1050)),torso=held&(y>380)&(y<1050)&(x>410)&(x<960))


def score(pred, target, areas, angles=None):
    if (pred.ndim!=2 or pred.shape!=target.shape or
            (angles is not None and angles.shape!=pred.shape)):
        raise ValueError("Mismatched depth grid")
    result = {}
    for name,m in areas.items():
        if m.shape!=pred.shape or m.dtype!=bool or not m.any():
            raise ValueError("No common rays")
        d = (pred[m].astype(float)-target[m])*1000
        if not np.isfinite(d).all():
            raise ValueError("Missing depth")
        absolute = np.abs(d)
        good = absolute<=1.
        row = dict(count=int(m.sum()),within1=int(good.sum()),medianMm=round(float(np.median(d)),5),
                   absoluteMm=np.percentile(absolute,[50,95,100]).round(5).tolist())
        if angles is not None:
            v = angles[m]
            if not np.isfinite(v).all() or v.min()<0 or v.max()>180:
                raise ValueError("Missing plane")
            row.update(within5=int((v<=5).sum()),both=int((good&(v<=5)).sum()))
        result[name] = row
    return result


def compare(work,*,also=None):
    folder = Path(work)
    cache = replay.Cache(folder,False)
    studio = replay.Front(cache,reserve=restrict)
    solver = studio.solver
    view = studio.trial.view
    shape = view.z.shape
    even,train = registered(solver.data,(0,2),solver,shape)
    if not np.array_equal(even,replay.repeated_depth(solver,view)):
        raise ValueError("Training range leaked another offset")
    areas = regions(view.valid,studio.contact,view.z,even)
    print("Training with 0 and 2, including calibration",flush=True)
    records = {}
    def check(key,mesh,flags,*_):
        if key in records or not key.isalnum():
            raise ValueError("Use a new trial name")
        path = folder/(key+".glb")
        mesh.export(path,flags)
        records[key] = dict(mesh=replay.digest(path)+".glb")
        print("Reopened",key,records[key]["mesh"][:10],flush=True)
        return replay.Surface.reload(path)
    _,quality,topology,chart = replay.assemble(studio,check,compare_average=True)
    if also is not None:
        extra = also(studio,folder,check,areas["blocks"].copy())
        if set(areas)&set(extra):
            raise ValueError("A new test replaced a reserved region")
        areas.update(extra)
    if any(t["state"]!="build" for t in cache.trace):
        raise ValueError("A field solve was reused")
    with np.load(solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        if not all(np.array_equal(solver.data[f"pointmap{i}"],data[f"pointmap{i}"]) for i in (0,2)):
            raise ValueError("Changed training data")
        odd,test = registered(data,(1,3),solver,shape)
    print("Measuring on 1 and 3",flush=True)
    def evaluate(z,angle=None):
        out = score(z,odd,areas,angle)
        out["ripple"] = ripple(z,view.valid&studio.contact)
        return out
    controls = dict(original=evaluate(view.z),even=evaluate(even))
    for key,stats in records.items():
        path = folder/(key+".glb")
        if replay.digest(path)+".glb"!=stats["mesh"]:
            raise ValueError("Changed surface")
        model,_ = replay.Surface.reload(path)
        ids,_,z = view.render(model.xyz,model.faces)
        if not np.array_equal(ids>=0,studio.contact):
            raise ValueError("Changed support")
        seen = view.valid&studio.contact
        n = replay.face_geometry(model.xyz,model.faces)[0] @ view.camera.R.T
        dot = np.einsum("ij,ij->i",n[ids[seen]],view.normal[seen])
        angle = np.full_like(view.z,np.nan)
        angle[seen] = np.degrees(np.arccos(dot.clip(-1.,1.)))
        stats.update(evaluate(z,angle))
        print(key,stats["blocks"],stats["ripple"]["bandUm"],flush=True)
    return dict(photo=studio.pin["source"],samples=replay.read(replay.HERE/"diagonal-fit.json")["samples"],
                train=train,test=test,camera=view.camera.record(),quality=quality,projection=chart,
                topology=topology,controls=controls,methods=records)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = replay.front.DEST
    base.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=base) as work:
        result = compare(work)
    if args.check:
        if result!=replay.read(replay.HERE/PIN):
            raise ValueError("Changed results with two reserved depth estimates")
    else:
        replay.atomic(base/PIN,replay.encode(result))
