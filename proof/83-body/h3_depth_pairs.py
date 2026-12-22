"""Audit repeated measurements on the same rays. No fit or resampling of the mesh."""
import cv2
import numpy as np
from scipy import ndimage

import h3_capture_fit as fit
from h3_sample_audit import sealed
from h3_balance_checks import bands
from h3_sample_review import front, read_build, HOME

LIMITS = front.quality.DEPTH


def projections(solver, view):
    """Use exactly the reference implementation and alternating registration blocks."""
    native = solver.standard
    shape = view.z.shape
    if tuple(2*s for s in native.z.shape)!=shape:
        raise ValueError("Check body registration grid")
    groups = {"single":(0,), "even":(0,2), "odd":(1,3), "mean":(0,2,1,3)}
    small,large,logs = {},{},{}
    for name,group in groups.items():
        raw = fit.combine([solver.data[f"pointmap{i}"] for i in group])[...,2]
        (s,t),residual = fit.register(raw,native)
        small[name] = fit.resize(raw,native.z.shape).astype(float)*s+t
        large[name] = (fit.resize(raw,shape).astype(float)*s+t).astype("f")
        logs[name] = dict(offsets=list(group),scale=round(float(s),10),origin=round(float(t),10),
                          held=residual)
    y,x = np.ogrid[:native.z.shape[0],:native.z.shape[1]]
    held = fit.interior(native.valid,8)&((x//48+y//48)%2==1)
    if any(n["held"]["count"]!=int(held.sum()) for n in logs.values()):
        raise ValueError("Changed registration split")
    yy,xx = np.ogrid[:shape[0],:shape[1]]
    interior = (ndimage.distance_transform_edt(view.valid)>10)&((xx//96+yy//96)%2==1)
    return large,dict(registration=logs,held=checks(small,held,2),interior=checks(large,interior,1))


def checks(fields, held, step):
    y,x = np.ogrid[:held.shape[0],:held.shape[1]]
    areas = dict(all=held,head=held&(y*step<350),feet=held&(y*step>1800),
                 sides=held&((x*step<275)|(x*step>1050)),torso=held&(y*step>380)&
                 (y*step<1050)&(x*step>410)&(x*step<960))
    def compare(other, mask):
        delta = (fields[other][mask]-fields["odd"][mask])*1000
        return dict(within1=int((np.abs(delta)<=1).sum()),medianMm=round(float(np.median(delta)),5),
                    absoluteMm=np.percentile(np.abs(delta),[50,95]).round(5).tolist())
    return {name:dict(count=int(mask.sum()),single=compare("single",mask),pairs=compare("even",mask))
            for name,mask in areas.items()}


def levels(original, repeated, height, valid):
    """Return exact simultaneous depth bins and strict contradictions.

    When the two depths differ by more than twice the tolerance there
    cannot be a third height inside both intervals. Use double precision
    for this bound. Never use a quantised preview as a measurement.
    """
    if (valid.dtype!=bool or original.ndim!=2 or valid.shape!=original.shape or
            original.shape!=repeated.shape or original.shape!=height.shape or
            any(not np.isfinite(t[valid]).all() for t in (height,original,repeated))):
        raise ValueError("Check registered depth fields")
    d0,_ = front.quality.bins(height[valid]-original[valid],LIMITS)
    d4,_ = front.quality.bins(height[valid]-repeated[valid],LIMITS)
    diff = original[valid].astype(float)-repeated[valid].astype(float)
    # The score uses float32 subtraction. Allow the corresponding endpoint
    # rounding so a tie can never be labelled a mathematical contradiction.
    cap = [2.*float(np.nextafter(np.float32(t),np.float32(np.inf))) for t in LIMITS]
    conflict = front.quality.bins(diff,cap)[0]
    both = np.maximum(d0,d4)
    if np.any(conflict>both):
        raise ValueError("A simultaneous pass cannot exceed its bound")
    return d0,d4,conflict,both


def attach(cache, v, hit, height, fields, item, result):
    """Store the second depth bin, disagreement bound and sign on exactly the same rays."""
    seen = (hit>=0)&v.valid
    repeated = fields["mean"]
    d0,d4,conflict,both = levels(v.z,repeated,height,seen)
    if bands(d0)!=result["depth"] or bands(d4)!=result["offset"]:
        raise ValueError("Original or repeated depth changed")
    qa = read_build(HOME,item["quality"])
    field = qa["steps"][item["build"]]["Front"]
    code = np.zeros_like(v.z,dtype=np.uint8)
    code[(hit>=0)&~v.foreground] = 1
    code[(hit<0)&v.foreground] = 2
    code[(hit>=0)&v.foreground&~v.valid] = 3
    code[seen] = 4+d4+4*conflict+16*(height[seen]<repeated[seen]).astype(np.uint8)
    ok,encoded = cv2.imencode(".png",code,[cv2.IMWRITE_PNG_COMPRESSION,6])
    if not ok or not np.array_equal(cv2.imdecode(encoded,cv2.IMREAD_UNCHANGED),code):
        raise ValueError("Lossy agreement map")
    field["pairImage"] = cache.blob(encoded.tobytes(),"png")
    field["pair"] = item["pair"] = bands(both)
    field["repeat"] = bands(d4)
    field["conflicts"] = [int((conflict>k).sum()) for k in range(3)]
    joint = np.full(v.valid.shape,3,dtype=np.uint8)
    joint[seen] = both
    for part in qa["windows"][item["build"]]["Front"].values():
        x,y,a,b = part["box"]
        part["pair"] = bands(joint[y:b,x:a])
    item["quality"] = sealed(cache,qa)
    a = np.abs(height[seen]-fields["even"][seen])<=.001
    b = np.abs(height[seen]-fields["odd"][seen])<=.001
    return dict(mesh=result["mesh"],build=item["build"],image=field["pairImage"],
        valid=item["valid"],covered=len(both),conflicts=field["conflicts"],pair=field["pair"],
        singleMiss=int((d0>0).sum()),rescued=int(((d0>0)&(d4==0)).sum()),
        even=int(a.sum()),odd=int(b.sum()),common=int((a&b).sum()))
