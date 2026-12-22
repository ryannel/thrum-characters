"""Calibrated comparisons of native model predictions on Orla's fixed front.

Inputs stay immutable. All angular checks use camera X right, Y up, Z forward
toward the eye. A calibration to an earlier field is never a metric target.
"""
import argparse
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

import h3_front_native as worker
from h3_front_observe import (angle, unit, distribution, interior, calibrate,
                              pairs, HERE, RUN, read, encode, atomic)
from h3_front_maps import blue_test
from h3_front_resolution import (resize, native, register, pair, variation, MIRROR, original,
                                 reversed_edges, summary)
from h3_front_sensor import SOURCE, PHOTO
from h3_local import sample
from h3 import digest

SHAPE=(5632,8448)
INPUT=worker.FOLDER/"returns"
PIN=HERE/"front-native.json"
METHODS=("meta","meta_pair","hfofficial","hfdirect","k0.4b","k0.4b_pair","k5b","k5b_pair",
         "hf1536raw","hf1536pair","hf1536y","hf2048raw","hf2048pair","hf2048y",
         "mg1536","mg2016","mg2496")


@lru_cache(maxsize=1)
def windows():
    return list(pairs())


@lru_cache(maxsize=1)
def receipt():
    report=worker.check(INPUT)
    if (worker.FOLDER/"padding").exists():
        from h3_native_padding import check
        folder=worker.FOLDER/"padding"
        data=check(folder,INPUT)
        report["reports"]["padding"]=digest(folder/"report.json")
        for key,row in data["items"].items():
            if not key.startswith("control_"):
                if key not in report["failed"] or key in report["items"]:
                    raise ValueError("No matching failed job")
                report["items"][key]=dict(row,recovery="padding")
    if digest(SOURCE)!=PHOTO:
        raise ValueError("Check original")
    return report


def array(k):
    plan=worker.planned()[k]
    item=receipt()["items"][k]
    group=plan["group"]
    folder=worker.FOLDER/item["recovery"] if "recovery" in item else INPUT/group
    a=np.load(folder/(k+".npy"),allow_pickle=False,mmap_mode="r")
    if group=="marigold":
        return a
    left,right=item["pad"]
    dx,dy=plan["shift"]
    # Preserve the decoder crop, including its rounding. The last two
    # shifted rows are empty wall only and are excluded by every test mask.
    out=a[dy:,left+dx:a.shape[1]-right+dx]
    return np.pad(out,((0,dy),(0,0),(0,0)),mode="edge") if dy else out


def fields(method,flip=False):
    if method.startswith("mg"):
        h=int(method[2:])
        tail="_flip" if flip else ""
        return array(f"mg_depth_{h}{tail}"),unit(array(f"mg_normals_{h}{tail}")),None
    if method.startswith("hf") and method[2:] in ("direct","official"):
        suffixes=[method[2:]]
        prefix="hf"
    elif method.startswith("hf"):
        h=int(method[2:6])
        prefix="hf"
        sub={"raw":["00"],"pair":["00","20"],"y":["00","02"],"xy":["00","20","02"]}[method[6:]]
        kind="flip" if flip else "frame"
        suffixes=[f"{h}_{kind}{s}" for s in sub]
    else:
        prefix=method.split("_")[0]
        suffixes=["0","2"] if method.endswith("_pair") else ["0"]
    def get(task):
        images=[array(f"{prefix}_{task}_{s}") for s in suffixes]
        return images[0] if len(images)==1 else sum(images)/len(images)
    xyz=get("pointmap")
    return xyz[:,:,2],unit(get("normal")),xyz


def tangent_check(xyz,n,mask):
    """Compare true point-grid tangents without an orthographic assumption."""
    dy,dx=np.gradient(xyz,axis=(0,1))
    # Camera Y and Z in the XYZ predictions are down and away. Reverse
    # the cross product to orient toward the camera, then change axes.
    normal=np.cross(dx[mask],dy[mask])*MIRROR
    lengths=np.linalg.norm(normal,axis=1)
    keep=lengths>1.e-12
    return dict(valid=int(keep.sum()),missing=int((~keep).sum()),
                error=distribution(angle(normal[keep],n[mask][keep])))


def in_window(array,box,shape):
    return unit(sample(array,box,shape,SHAPE))


def check_window(estimate,local,box,mask):
    local_shape=local.shape[:2]
    frame=in_window(estimate,box,local_shape)
    matrix,stats=calibrate(local,frame,mask)
    y,x=np.indices(mask.shape)
    core=interior(mask,8)&((x//96+y//96)%2==1)
    core[:6]=core[-6:]=False
    core[:,:6]=core[:,-6:]=False
    return dict(before=stats["heldBefore"],after=stats["heldAfter"],rotation=stats["rotvecDeg"],
                change=variation(frame@matrix.T,local,core))


# Vertical transects placed in the original photograph before comparing
# the new estimators. Report normal swing, never reward amplitude alone.
SITES={
    "fold":("head",2676,771,8),
    "lid":("head",2676,798,6),
    "lip":("head",2830,1116,6),
    "palm":("hand0",963,4353,7),
}


def at_pixels(a,box,x,y):
    left,top,right,bottom=box
    ys=((np.asarray(y,np.float32)+.5-top)*(len(a)/(bottom-top))-.5)
    xs=ys*0+((x-left+.5)*a.shape[1]/(right-left)-.5)
    return cv2.remap(a,xs,ys,cv2.INTER_LINEAR).reshape(len(ys),-1)


def probes(n,box=(0,0,*SHAPE),region=None):
    out={}
    for k,(where,x,y,space) in SITES.items():
        if region and where!=region:
            continue
        a,b=unit(at_pixels(n,box,x,[y-space,y+space]))
        # Retain the sign of the principal vertical bend as well as total change.
        ys=np.arange(y-10,y+11)
        aa=unit(at_pixels(n,box,x,ys-space))
        bb=unit(at_pixels(n,box,x,ys+space))
        upward=bb[:,1]-aa[:,1]
        peak=np.argmax(upward)
        out[k]=dict(turn=round(float(angle(a[None],b[None])[0]),3),
                    up=round(float(b[1]-a[1]),4),peakY=int(ys[peak]),
                    maxUp=round(float(upward[peak]),4))
    return out


def source_check():
    with Image.open(SOURCE) as image:
        if image.size!=SHAPE:
            raise ValueError("Check source grid")
        img=image.convert("L")
    info={}
    for k,(region,x,y,space) in SITES.items():
        gray=np.asarray(img.crop((x-3,y-space,x+4,y+space+1))).mean(axis=1)
        info[k]=dict(region=region,x=x,y=y,spacing=2*space,minimumY=int(y-space+gray.argmin()),
                     minLuma=round(float(gray.min()),3),start=round(float(gray[0]),3),
                     end=round(float(gray[-1]),3))
    return info


def one(method,base):
    z,n,xyz=fields(method)
    v=base.view
    mirror=method in ("mg2016","hf1536pair","hf2048pair","hf1536raw","hf2048raw")
    if mirror:
        row=pair((z,n),fields(method,True)[:2],v)
    else:
        row=native(z,n,v)
    mask=resize(interior(v.valid,8),z.shape)
    if xyz is not None:
        row.update(x=reversed_edges(xyz[:,:,0],mask),
                   tangent=tangent_check(xyz,n,mask))
    row["probes"]=probes(n)
    row["tint"]=blue_test(base,n)
    for region,box,whole,local,valid in windows():
        row[region]=check_window(n,local,box,valid)
    return row


def parity():
    """Only make an implementation comparison when the input bytes match."""
    data=receipt()["items"]
    out={}
    for task in worker.HUMAN:
        k,v=f"meta_{task}_0",f"hf_{task}_official"
        if data[k]["input"]!=data[v]["input"]:
            raise ValueError("Check input bytes")
        a,b=array(k),array(v)
        view=original().view
        inside=resize(interior(view.valid,8),a.shape[:2])
        delta=np.abs(a[inside].astype(float)-b[inside])
        row=dict(tensor=data[k]["input"],samples=int(inside.sum()),
                 channelMedian=np.median(delta,axis=0).round(9).tolist(),
                 channelP99=np.percentile(delta,99,axis=0).round(9).tolist(),
                 max=round(float(delta.max()),9))
        if task=="pointmap":
            row["scales"]=[round(data[key]["scalar"],8) for key in (k,v)]
            zz=[u[:,:,2] for u in (a,b)]
            zs=[z[inside]*gain+bias for z in zz for gain,bias in [register(z,view)[0]]]
            row["matchedDepth"]=summary(zs[0]-zs[1])
        else:
            row["direction"]=distribution(angle(a[inside],b[inside]))
        out[task]=row
    return out


def describe():
    report=receipt()
    controls={}
    from h3_front_observe import source_windows
    for where,box,n,z,rgb in source_windows():
        controls.update(probes(n,box,where))
    return dict(schema=1,receipts=report["reports"],environment=report["env"],
                versions=report["versions"],source=PHOTO,failures=report["failed"],
                colour=source_check(),window=controls)


def estimate_shift(estimate,local,box,mask):
    """Fit one translation on even blocks. Evaluate on odd blocks only."""
    from scipy.ndimage import map_coordinates
    valid=interior(mask,10)
    y,x=np.nonzero(valid)
    frame=in_window(estimate,box,local.shape[:2]).astype("f")
    r,stats=calibrate(local,frame,mask)
    held=(x//96+y//96)%2==1
    # Compare direction changes along axes, independent of global pitch.
    def difference(x,y,shift,a):
        def at(dx,dy):
            return np.stack([map_coordinates(c,(y+dy+shift[1],x+dx+shift[0]),order=1,mode="nearest")
                        for c in np.moveaxis(a,2,0)],axis=-1).astype(float)
        return np.hstack([at(4,0)-at(-4,0),at(0,4)-at(0,-4)])
    x0,y0=x[~held][::8],y[~held][::8]
    frame=(frame@r.T).astype("f")
    b=difference(x0,y0,(0,0),local)
    def residual(dx):
        return (difference(x0,y0,dx,frame)-b).ravel()
    from scipy.optimize import minimize
    def loss(dx):
        return np.sqrt(.02**2+residual(dx)**2).mean()
    shift=minimize(loss,[0.,0.],method="Powell",bounds=[(-6.,6.),(-6.,6.)],
                   options=dict(xtol=.025,ftol=1.e-6)).x
    x1,y1=x[held],y[held]
    truth=difference(x1,y1,(0,0),local)
    def check(delta):
        target=difference(x1,y1,delta,frame)
        return round(float(np.sum(target*truth)/np.sqrt((target**2).sum()*(truth**2).sum())),5)
    size=(np.array(box[2:])-np.array(box[:2]))/np.array(local.shape[:2][::-1])
    return dict(train=len(y0),held=len(y1),sampleOffsetXY=(shift*size).round(3).tolist(),
                before=check((0,0)),after=check(shift))

def offsets():
    from h3_front_maps import maps
    out={}
    for region,box,whole,local,valid in windows():
        if region in ("head","hand0","hand1"):
            out[region]={}
            for k in ("raw","s1536","s2048","s4096"):
                out[region][k]=estimate_shift(maps(k)[1],local,box,valid)
    return out


def inspect(methods):
    base=original()
    report=describe()
    rows={}
    for name in methods:
        r=one(name,base)
        rows[name]=r
        print(name,r["shape"],r.get("x",{}).get("reversed"),r["slopeOwn"]["median"],
              r["normalOriginal"]["median"],r["toOriginal"]["medianMm"],
              r["head"]["after"]["median"],r["hand0"]["after"]["median"],flush=True)
    return dict(report,rows=rows)


def precision_control(v,raw,shifted):
    def score(a,b):
        xyz=(a+b)*.5
        row=native(xyz[:,:,2],None,v)
        core=resize(interior(v.valid,8),xyz.shape[:2])
        return dict(median=row['slopeOriginal']['median'],p95=row['slopeOriginal']['p95'],
                    reversed=reversed_edges(xyz[:,:,0],core)['reversed'],
                    levels=int(len(np.unique(a[:,:,2][core]))))
    return dict(fp32=score(raw,shifted),fp16storage=score(raw.astype("f2").astype("f"),shifted.astype("f2").astype("f")))


TABLE={
    "meta":("meta","Meta 5B","One pass","Official 1K model and input processor. Inspect the diagonal stripes in slopes before any export."),
    "pair":("meta_pair","Meta pair","Two passes","Two full-frame estimates, two columns apart. Undo the shift by indexing. Average each ray and renormalise the paired normals."),
    "hf":("hfofficial","HF 5B","Same tensor","The Transformers model sees the identical input tensor as the Meta model. Compare their raw depth slopes."),
    "kijai":("k5b_pair","Kijai 5B","FP16 pair","The community loader returns half precision. Two passes remove most large ridges but the smaller steps remain."),
    "small":("k0.4b_pair","Kijai 0.4B","FP16 pair","The same two-pass method fails to correct the smaller model’s depth."),
    "middle":("hf1536pair","5B · 1.5K","Two passes","A close whole-frame match to head directions in the archived window after fitting a single rotation. Check the hands separately."),
    "large":("hf2048pair","5B · 2K","Two passes","Finer relief at the eyelids. Compare depth slopes and check the held change of direction before using it."),
    "mg":("mg2016","Marigold","V2 · 2K","Both Comfy templates, including their different task adapters. Compare the slopes and normals at the same camera.")
}


def panel(evidence):
    from h3_front_maps import publish_map, bank
    if evidence["source"]!=PHOTO:
        raise ValueError("Check input identity")
    cache=bank.Cache(bank.BANK,False)
    labels={k:v[1:] for k,v in TABLE.items()}
    def inputs(k):
        z,n,_=fields(TABLE[k][0])
        return z,n,None
    rows={}
    base=original()
    for key,(method,*_) in TABLE.items():
        stats=evidence["rows"][method]
        row=publish_map(cache,base,key,stats,fields=inputs,labels=labels)
        for part,title in (("head","Head"),("hand0","Hand A"),("hand1","Hand B")):
            before,after=(stats[part][k]["median"] for k in ("before","after"))
            row["detail"][title+" · window"]=f"{before:.2f}° → {after:.2f}°"
        row["note"]+=" Window figures compare held directions before and after a rotation. Centred slopes can miss alternating steps."
        rows[key]=row
    return dict(order=list(rows),items=rows,source=PHOTO)


def report():
    data=receipt()
    if set(data["items"])!=set(worker.planned()) or any(data["exit"].values()):
        raise ValueError("Missing or interrupted measurement")
    return dict(inspect(METHODS),parity=parity(),offsets=offsets(),precision=precision_control(
                original().view,array("meta_pointmap_0"),array("meta_pointmap_2")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    from h3_front_maps import attach
    evidence=report()
    evidence["review"]=attach(read(HERE/"front-review.json"),panel(evidence))
    print("http://127.0.0.1:5204/sculpt/?walk="+evidence["review"]["report"]+
          "&run=balanced&page=inputs&sensor=pair&peer=slope&against=meta&field=slope")
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Different native measurements")
        print("Verified",PIN)
    else:
        RUN.mkdir(parents=True,exist_ok=True)
        atomic(RUN/PIN.name,encode(evidence))
