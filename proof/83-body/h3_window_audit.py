"""Evaluate five windows on the same exposure. Keep extra context for checking."""
import argparse
from functools import lru_cache

import numpy as np
from h3_front_observe import (angle, unit, distribution, interior, calibrate, HERE,
                              RUN, read, encode, atomic)
from h3_front_resolution import resize, register, variation, MIRROR, original, summary
from h3_front_signal import energy
from h3_front_maps import camera_slopes
from h3_native_audit import (receipt, fields, in_window, windows, probes, PIN as FRAME_PIN,
                             PHOTO, SHAPE, worker)
from h3_local import sample
from h3_native_windows import check, BOXES, expand
from h3 import digest

PIN=HERE/"front-windows.json"
BANK=worker.FOLDER/"windows"


def array(part,name):
    return np.load(BANK/f"{part}_{name}.npy",allow_pickle=False,mmap_mode="r")


def local_z(part,context=False):
    """Same-ray average. Mark the final two columns unsupported."""
    key="contextz" if context else "z"
    raw=array(part,key)
    shift=array(part,key+"2")
    out=raw.copy()
    out[:,:-2]=(raw[:,:-2]+shift[:,2:])*.5
    return out


def in_box(a,outer,box,shape):
    x,y,r,b=outer
    left,top,right,bottom=box
    if not (x<=left<right<=r and y<=top<bottom<=b):
        raise ValueError("Check crop registration")
    return sample(a,[left-x,top-y,right-x,bottom-y],shape,(r-x,b-y))


def core_pixels(mask,margin=8):
    core=interior(mask,margin)
    core[:margin]=core[-margin:]=False
    core[:,:margin]=core[:,-margin:]=False
    return core


def compare(target,prediction,valid):
    matrix,stats=calibrate(target,prediction,valid)
    y,x=np.indices(valid.shape)
    core=core_pixels(valid,12)&((x//96+y//96)%2==1)
    aligned=prediction@matrix.T
    changes={str(k):variation(aligned,target,core,pixels=k) for k in (2,6,12)}
    return dict(pre=stats["heldBefore"],post=stats["heldAfter"],degrees=stats["rotvecDeg"],
                chords=changes,centres=int(core.sum()))


def fit_depth(z,anchor,valid):
    """One linear range calibration on even blocks. Extrapolate to the odd blocks."""
    y,x=np.nonzero(valid)
    train=(x//96+y//96)%2==0
    q=z[valid].astype(float)
    ref=anchor[valid].astype(float)
    a=np.column_stack([q[train],np.ones(train.sum())])
    b=ref[train]
    fit=np.linalg.lstsq(a,b,rcond=None)[0]
    for _ in range(4):
        w=(1+((a@fit-b)/.005)**2)**(-.25)
        fit=np.linalg.lstsq(a*w[:,None],b*w,rcond=None)[0]
    if not np.isfinite(fit).all():
        raise ValueError("Invalid scale")
    depth=fit[0]*z.astype(float)+fit[1]
    return depth,dict(fit=fit.round(8).tolist(),held=summary((depth-anchor)[valid][~train]))


@lru_cache(maxsize=1)
def registered_depth():
    v=original().view
    z=fields("meta_pair")[0]
    k,b=register(z,v)[0]
    return z.astype(float)*k+b


def depth_test(name,box,valid,base,context,ref):
    v=original().view
    scale=v.camera.scale*SHAPE[1]/len(v.z)*len(valid)/(box[3]-box[1])
    target=sample(registered_depth(),box,valid.shape,SHAPE)
    core=core_pixels(valid)
    z=local_z(name)
    z2=local_z(name,True)
    outer=expand(box)
    ref_z=in_box(z2,outer,box,valid.shape)
    mask=core_pixels(valid)
    y,x=np.indices(valid.shape)
    held=mask&((x//96+y//96)%2==1)
    aligned,reg=fit_depth(z,target,core)
    other,reg2=fit_depth(ref_z,target,core)
    base_slope=camera_slopes(aligned,scale)
    raw=array(name,"z")
    first,reg0=fit_depth(raw,target,core)
    unpaired=camera_slopes(first,scale)
    # Check extra context on its own native grid before sampling back.
    k,b=reg2["fit"]
    angular=scale*(box[3]-box[1])/(outer[3]-outer[1])
    alt=camera_slopes(z2.astype(float)*k+b,angular)
    alt=unit(in_box(alt,outer,box,valid.shape))
    return dict(pixelMm=round(1000/scale,6),toFull=reg,contextToFull=reg2,
                repeat=summary((aligned-other)[held]),rawPower=energy(raw,mask),
                power=energy(z,mask),before=distribution(angle(unpaired[held],base[held])),
                own=distribution(angle(base_slope[held],base[held])),
                toContext=distribution(angle(base_slope[held],context[held])),
                contextOwn=distribution(angle(alt[held],context[held])),
                toFullNormal=distribution(angle(base_slope[held],ref[held])))


def region_score(name,box,archived,valid,candidates):
    base=array(name,"base")
    n=unit(base)
    ctx=unit(in_box(array(name,"context"),expand(box),box,valid.shape))
    mirror=unit(array(name,"mirror")[:,::-1]*MIRROR)
    large=unit(resize(array(name,"large"),valid.shape))
    reverse=unit(resize(array(name,"reverse")[:,::-1]*MIRROR,valid.shape))
    rows={**{k:in_window(pred,box,valid.shape) for k,pred in candidates.items()},
          "crop":n,"large":large}
    pivot=rows["frame1536"]
    repeated=distribution(angle(n[valid],archived[valid]))
    # The larger box is excluded from fitting. Report both the camera-space
    # value and the effect of one rotation fitted on even blocks.
    results=dict(repeated=repeated,box=box,expanded=expand(box),
        change={k:compare(ctx,row,valid) for k,row in rows.items()},
        mirror=compare(mirror,n,valid),reverse=compare(reverse,large,valid),
        depth=depth_test(name,box,valid,n,ctx,pivot))
    results["sites"]={k:probes(a,box,name) for k,a in dict(rows,context=ctx,mirror=mirror,
                                      reverse=reverse).items()} if name in ("head","hand0") else {}
    print(name, "replay",repeated["median"],"mirrors",results["mirror"]["pre"]["median"],
        results["reverse"]["pre"]["median"],"depth",results["depth"]["own"]["median"],
        results["depth"]["repeat"]["medianMm"],flush=True)
    for k,value in results["change"].items():
        print(k,value["pre"]["median"],value["post"]["median"],
              value["chords"]["2"],value["chords"]["6"],flush=True)
    return results


def report():
    rec=check(BANK)
    earlier=receipt()
    controls=read(FRAME_PIN)
    if earlier["reports"]!=controls["receipts"] or rec["source"]!=PHOTO:
        raise ValueError("Restore the prior controls")
    data={name:fields(key)[1] for name,key in
          [("frame1024","meta_pair"),("frame1536","hf1536pair"),("frame2048","hf2048pair")]}
    rows={}
    for name,box,_,n,valid in windows():
        if name not in BOXES:
            continue
        if tuple(box)!=BOXES[name]:
            raise ValueError("Reference changed")
        rows[name]=region_score(name,box,n,valid,data)
    if set(rows)!=set(BOXES):
        raise ValueError("No matching window")
    return dict(schema=1,source=PHOTO,whole=digest(FRAME_PIN),receipt=digest(BANK/"report.json"),
                versions=rec["versions"],rows=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=report()
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Different window measurements")
        print("Verified",PIN)
    else:
        atomic(RUN/PIN.name,encode(evidence))
