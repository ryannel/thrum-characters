"""Separate a constant axial discrepancy from the shape of the feet.

This is a diagnostic on a sealed mesh. Never apply the shift to an export.
"""
import numpy as np
from scipy import ndimage

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from depth.section import Portrait,raster_camera


def chord(errors,mask,size):
    """Absolute error of a relative depth change. Require a complete run."""
    if type(size) is not int or size<=0:
        raise ValueError("Check chord length")
    errors = errors.astype(float,copy=False)
    parts = []
    for z,ok in ((errors,mask),(errors.T,mask.T)):
        if z.shape[1]<=size:
            continue
        solid = ndimage.minimum_filter1d(ok,size+1,axis=1,mode="constant")
        use = solid[:,(size+1)//2:(size+1)//2+ok.shape[1]-size]
        parts.append((z[:,size:]-z[:,:-size])[use])
    if not parts:
        raise ValueError('Chord exceeds observation grid')
    absolute = np.abs(np.concatenate(parts))
    if not len(absolute) or not np.isfinite(absolute).all():
        raise ValueError("No complete depth comparisons")
    return dict(count=len(absolute),within=int((absolute<=1.).sum()),
                mm=np.percentile(absolute,[50,95]).round(6).tolist())


def origin(z,target,train,held):
    if (z.ndim!=2 or any(a.shape!=z.shape for a in (target,train,held)) or
            train.dtype!=bool or held.dtype!=bool or (train&held).any() or
            not train.any() or not held.any()):
        raise ValueError("Expected separate calibration and test blocks")
    error = (z.astype(float)-target)*1000.
    if not np.isfinite(error[train|held]).all():
        raise ValueError("Incomplete depth predictions")
    adjustment = float(np.median(error[train]))
    def counts(x):
        return dict(within=int((np.abs(x)<=1.).sum()),mm=np.percentile(np.abs(x),[50,95]).round(6).tolist())
    return dict(calibration=int(train.sum()),count=int(held.sum()),shiftMm=round(adjustment,6),
                raw=counts(error[held]),relative=counts(error[held]-adjustment),
                chords={str(k):chord(error,held,k) for k in (4,16,32)})


def inspect(valid,first,train_pair,test_pair,surface):
    y,x = np.ogrid[:valid.shape[0],:valid.shape[1]]
    legs = (y>1800)&(ndimage.distance_transform_edt(valid)>10.)
    cal = (x//96+y//96)%2==0
    return {k:origin(z,test_pair,legs&cal,legs&~cal)
            for k,z in (("original",first),("even",train_pair),("inset",surface))}


def check(directory,result):
    path = directory/"inset.glb"
    if replay.digest(path)+".glb"!=result["methods"]["inset"]["mesh"]:
        raise ValueError("Changed front at the feet")
    model,_ = replay.Surface.reload(path)
    solver,_,_,_,_ = replay.start("feather")
    v = replay.read_front(solver.spec).view
    # Use the same two-times registration as the reserved front.
    grid = v.z.shape
    camera = Portrait(**result["camera"])
    ids,_,surface = raster_camera(camera,camera.project(model.xyz),model.faces,*grid[::-1])
    raw,valid = v.z,v.valid
    even,te = reserve.registered(solver.data,(0,2),solver,grid)
    odd,tt = reserve.registered(solver.data,(1,3),solver,grid)
    if te!=result["train"] or tt!=result["test"]:
        raise ValueError("Different depth calibration")
    areas = reserve.regions(valid,ids>=0,raw,even)
    records = inspect(valid,raw,even,odd,surface)
    for k,data in records.items():
        ref = (result["methods"] if k=="inset" else result["controls"])[k]["feet"]
        if (ref["count"]!=data["count"] or ref["count"]!=int(areas["feet"].sum())
                or ref["within1"]!=data["raw"]["within"]):
            raise ValueError("Changed foot sample")
    return records
