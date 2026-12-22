"""Audit one unfiltered front. No local inference, look-ahead or image generation."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from h3_front_sensor import FOLDER, SIZES, PHOTO
from h3_front_observe import (angle, unit, distribution, calibrate, pairs, interior, read_photo, RAW,
                             HEIGHT, HERE, JOB, read, RUN, atomic, encode, digest)
from h3_front_signal import energy, reversed_edges

PIN=HERE/"front-sensors.json"
SIZE=(682,1023)
MIRROR=np.array([-1,1,1],np.float32)


def field(name):
    for part in ("result","corrected","scale","direct"):
        path=FOLDER/part/(name+".npy")
        if path.is_file():
            return np.load(path,allow_pickle=False,mmap_mode="r")
    raise FileNotFoundError(name)


def original():
    return read_photo(JOB,read(HERE/"h3-turns.json")["files"],HEIGHT,factor=1)


def resize(x,shape):
    """Only for registration across grids. Native statistics use untouched samples."""
    if shape==x.shape[:2]:
        return x
    mode=cv2.INTER_NEAREST_EXACT if x.dtype==bool else cv2.INTER_LINEAR
    src=x.astype("uint8") if x.dtype==bool else x
    return cv2.resize(src,shape[::-1],interpolation=mode).astype(x.dtype,copy=False)


def register(z,view):
    """One scale and offset on alternating blocks checked on the remaining blocks."""
    mask=interior(view.valid,8)
    y,x=np.nonzero(mask)
    train=(x//48+y//48)%2==0
    values=resize(z,view.z.shape)[mask].astype(float)
    ref=view.z[mask].astype(float)
    a=np.column_stack([values[train],np.ones(train.sum())])
    b=ref[train]
    fit=np.linalg.lstsq(a,b,rcond=None)[0]
    for _ in range(3):
        w=(1+((a@fit-b)/.01)**2)**(-.25)
        fit=np.linalg.lstsq(a*w[:,None],b*w,rcond=None)[0]
    scale,bias=fit
    if not (np.isfinite(fit).all() and scale<0):
        raise ValueError("Check positive-away convention")
    residual=values[~train]*scale+bias-ref[~train]
    return fit,summary(residual)


def summary(delta):
    d=np.abs(delta)
    return dict(count=len(delta),medianMm=round(1000*float(np.median(d)),4),
                p95Mm=round(1000*float(np.percentile(d,95)),4))


def native(z,n,view):
    """Evaluate native unfiltered depth slopes, no fitted geometry or edge smoothing."""
    mask=resize(interior(view.valid,8),z.shape)
    fit,agreement=register(z,view)
    y,x=np.nonzero(mask)
    scale=view.camera.scale*len(z)/len(view.z)
    def normals(step):
        k=scale*fit[0]/(2.*step)
        dx=z[y,x+step].astype(float)-z[y,x-step]
        dy=z[y+step,x].astype(float)-z[y-step,x]
        return unit(np.column_stack([-dx*k,dy*k,np.ones(len(x))]))
    raw=normals(1)
    target=resize(view.normal,z.shape)[mask]
    r=dict(shape=list(z.shape),diagonal=energy(z,mask),toOriginal=agreement,
           slopeOriginal=distribution(angle(raw,target)),fit=fit.round(8).tolist())
    if n is not None:
        r["normalOriginal"]=distribution(angle(n[mask],target))
        r["slopeOwn"]=distribution(angle(raw,n[mask]))
    return r


def unpad(name):
    # The 1024 x 768 output includes 43 columns of padding on either side.
    # Preserve all 1024 rows instead of resizing to the archived 1023.
    a=field(name)
    dx=int(name[-1]) if "_dx" in name else 0
    return a[:,43+dx:725+dx]


def level(h,flip=False):
    key="full"+str(h)+("flip" if flip else "")
    return field("pointmap_"+key),field("normal_"+key)


def other_david(flip=False):
    # Preserve the sample grid of the square DAViD control. The symmetric
    # padding is 85 1/3 pixels at output. Keep pixel centres inside the crop.
    a=field("david_flip" if flip else "david_full")[:,85:427]
    return a[:,:,0],unit(a[:,:,1:4])


def direct(variant):
    xyz=unpad("pointmap"+variant)
    n=unit(unpad("normal"+variant))
    return xyz[:,:,2],n


def pair(primary,mirror,view):
    z,n=primary
    rev,flip=mirror
    row=native(z,n,view)
    rev=rev[:,::-1]
    core=resize(interior(view.valid,8),z.shape)
    k,b=register(rev,view)[0]
    ka,ba=row["fit"]
    y=ka*z[core].astype(float)+ba
    r=k*rev[core].astype(float)+b
    row["mirrorDepth"]=summary(r-y)
    row["mirrorDiagonal"]=energy(rev,core)
    if n is not None:
        row["mirrorNormal"]=distribution(angle(n[core],flip[:,::-1][core]*MIRROR))
    return row


def variation(a,b,mask,*,pixels=6):
    """Cosine overlap and gain of normal changes across two perpendicular segments."""
    y,x=np.nonzero(mask)
    if (a.shape!=b.shape or a.shape!=mask.shape+(3,) or not len(x) or pixels<1 or
            min(y.min(),x.min(),len(a)-1-y.max(),a.shape[1]-1-x.max())<pixels):
        raise ValueError("Check detail chord and common support")
    aa=ab=bb=0.
    for u,v in [(pixels,0),(0,pixels)]:
        da=(a[y+v,x+u]-a[y-v,x-u]).astype(float)
        db=(b[y+v,x+u]-b[y-v,x-u]).astype(float)
        aa+=np.sum(da*da)
        ab+=np.sum(da*db)
        bb+=np.sum(db*db)
    if not min(aa,bb)>0:
        raise ValueError("Insufficient variation")
    return dict(cosine=round(float(ab/np.sqrt(aa*bb)),5),gain=round(float(np.sqrt(aa/bb)),5))


def windows():
    from h3_local import sample
    info={}
    for region,box,whole,local,valid in pairs():
        rows={}
        for h in SIZES:
            def register_crop(n):
                return unit(sample(n,box,local.shape[:2],(5632,8448)))
            first=register_crop(field("normal_full"+str(h)))
            flip=register_crop(field("normal_full"+str(h)+"flip")[:,::-1])*MIRROR
            rot,a=calibrate(local,first,valid)
            # Do not let a local rotation inflate the mirror comparison.
            y,x=np.indices(valid.shape)
            core=interior(valid,8)&((x//96+y//96)%2==1)
            core[:6]=core[-6:]=False
            core[:,:6]=core[:,-6:]=False
            rows[str(h)]=dict(after=a["heldAfter"],before=a["heldBefore"],
                        rotation=a["rotvecDeg"],heldChords=int(2*core.sum()),
                        change=variation(first@rot.T,local,core),
                        mirror=variation(first,flip,core))
        info[region]=rows
        print(region,[(h,round(r["after"]["within5"]/r["after"]["count"]*100,1),
                       r["change"]["cosine"],r["change"]["gain"]) for h,r in rows.items()],flush=True)
    return info


def position(view):
    center=field("normal_shift1")
    mask=resize(interior(view.valid,8),center.shape[:2])
    return {str(top):calibrate(center,field("normal_shift"+str(i)),mask)[1]
            for i,top in [(0,-128),(2,128)]}


def inspect_grid(photo):
    result={}
    core=interior(photo.view.valid,8)
    with np.load(RAW/JOB/"fields.npz",allow_pickle=False) as data:
        if (not np.array_equal(data["pointmap"][:,:,2],field("pointmap_full1024")) or
                not np.array_equal(data["normal"],field("normal_full1024"))):
            raise ValueError("The archived 1K reference no longer reproduces")
        for key,d in [("point",data["pointmap"]),("normal",data["normal"]),("rgb",photo.rgb)]:
            result[key]=[energy(c,core) for c in d.transpose(2,0,1)]
        result["x"]=reversed_edges(data["pointmap"][:,:,0],core)
    return result


def direct_tests(view):
    rows={}
    for variant in ["5_default","5_fp32","5_dx1","5_dx2","5_dx3","1_fp32"]:
        xyz=unpad("pointmap"+variant)
        z,n=direct(variant)
        core=resize(interior(view.valid,8),z.shape)
        item=native(z,n,view)
        item["point"]=[energy(c,core) for c in xyz.transpose(2,0,1)]
        item["normal"]=[energy(c,core) for c in n.transpose(2,0,1)]
        item["x"]=reversed_edges(xyz[:,:,0],core)
        rows[variant]=item
    return rows


def audit():
    from h3_front_clean import check as verify_direct
    from h3_front_large import check as verify_sweep
    import h3_front_memory
    from h3_front_sensor import verify,versions,expected
    initial=verify(FOLDER/"result",code=versions())
    second=h3_front_memory.check(FOLDER/"corrected",FOLDER/"result")
    third=verify_sweep(FOLDER/"scale",FOLDER)
    direct=verify_direct(FOLDER/"direct")
    total=set(initial["items"])|set(second["items"])|set(third["items"])
    if total!=set(dict(expected())) or direct["failed"] or third["failed"]:
        raise ValueError("Incomplete controls")
    dirs=["result","corrected","scale","direct"]
    return dict(source=PHOTO,receipts={d:digest(FOLDER/d/"measurements.json") for d in dirs},
                original=len(initial["items"]),corrections=[len(second["items"]),len(third["items"])],
                control=third["control"],attempts=len(direct["items"]),default=direct["defaults"])


def report():
    receipt=audit()
    base=original()
    view=base.view
    rows={}
    for h in SIZES:
        rows[str(h)]=pair(level(h),level(h,True),view)
    rows["s1"]=pair(direct("1_fp32"),direct("1_flip"),view)
    rows["david"]=pair(other_david(),other_david(True),view)
    for h in (504,1008,2016):
        rows["mono"+str(h)]=pair((field(f"mono{h}_fp32"),None),(field(f"mono{h}_flip"),None),view)
    for k,item in rows.items():
        print(k,item["diagonal"],item["slopeOriginal"]["median"],item.get("slopeOwn",{}).get("median"),
              item["toOriginal"]["medianMm"],item["mirrorDepth"]["medianMm"],
              item.get("mirrorNormal",{}).get("median"),flush=True)
    probes=direct_tests(view)
    for k,x in probes.items():
        print(k,x["point"],x["x"],x["slopeOwn"]["median"],flush=True)
    return dict(schema=1,receipt=receipt,archive=inspect_grid(base),rows=rows,
                direct=probes,shift=position(view),detail=windows())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=report()
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Measurements changed")
        print("Verified",PIN)
    else:
        atomic(RUN/PIN.name,encode(evidence))
