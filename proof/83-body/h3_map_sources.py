"""Keep all the saved depth and normal samples inspectable, separately from scoring."""
import argparse
import base64

import cv2
import numpy as np

from h3 import SIZE
from h3_body import read_view
from h3_capture_fit import crop_pair
from h3_review_detail import REGIONS
from h3_balance_detail import directions
from h3_local import bank,byte,unit
from h3_front_sections import (start,read_front,read_build,sealed,read,HERE,HOME,BANK,Cache,
                               front,atomic,encode,BLOCK)

PIN = "source-study.json"
SUMMARY = "source-checks.json"
REASONS = ("Included","Outside colour outline","Outside initial outline","Border",
           "Grazing or back facing","Depth range","Outside common close-up sample","Torso check only")


def classify(visible,initial,nz,z,valid):
    """Explain the historic mask. Preserve the underlying values for every class."""
    if (visible.ndim!=2 or not visible.shape==initial.shape==nz.shape==z.shape==valid.shape
            or not visible.dtype==initial.dtype==valid.dtype==bool
            or not np.isfinite(nz).all() or not np.isfinite(z).all()):
        raise ValueError("Check body map grids")
    inside = cv2.erode(initial.astype("uint8"),np.ones((5,5),"uint8")).astype(bool)
    facing = inside&(nz>.16)
    if not facing.any():
        raise ValueError("No body directions")
    centre = np.median(z[facing])
    groups = np.select([~visible,~initial,~inside,~facing,np.abs(z-centre)>=.85],
                       [1,2,3,4,5],default=0).astype("uint8")
    if not np.array_equal(groups==0,valid):
        raise ValueError("Changed the original whole-body sample")
    return groups,centre


def counts(groups):
    return {reason:int(np.sum(groups==k)) for k,reason in enumerate(REASONS)}


def window(shape,box):
    """Select source centres in the same half-open photo window at any scale."""
    y,x = np.ogrid[:shape[0],:shape[1]]
    a,b,c,d = box
    u,v = (x+.5)*SIZE[0]/shape[1],(y+.5)*SIZE[1]/shape[0]
    return (u>=a)&(u<c)&(v>=b)&(v<d)


def pack(normal,z,group):
    # The local viewer only needs one tile per mark. No depth clipping, palette
    # or precision loss in the readout, even on background or excluded samples.
    if (not normal.shape==z.shape+(3,) or not z.shape==group.shape or z.ndim!=2
            or not normal.dtype==z.dtype==np.dtype("float32") or group.dtype!=np.uint8
            or not np.isfinite(normal).all() or not np.isfinite(z).all() or
            not group.size or group.max()>=len(REASONS)):
        raise ValueError("Invalid native samples")
    values = np.dstack((normal,z)).astype("<f4",copy=False)
    return base64.b64encode(values.tobytes()+group.tobytes()).decode("ascii")


def publish(cache,bank_cache,box,normal,z,group,adjusted=None):
    """Use every source value. Compress the depth *display* with a monotonic curve."""
    h,w = group.shape
    sample = z[group==0]
    if not sample.size and (group==7).all():
        sample = z[normal[...,2]>.16]
    if not sample.size:
        raise ValueError("No points for depth contrast")
    lo,hi = np.percentile(sample,[1,99])
    mid = .5*(lo+hi)
    scale = max((hi-lo)*.16,1.e-6)
    gray = byte(.5+np.arctan((mid-z.astype(float))/scale)/np.pi)
    def image(n):
        return bank.image(bank_cache,byte(.5+.5*n))
    result = dict(box=list(box),size=[w,h],normal=image(unit(normal)),
                  depth=bank.image(bank_cache,gray),tiles={},counts=counts(group))
    if adjusted is not None:
        if adjusted.shape!=normal.shape or not np.isfinite(adjusted).all():
            raise ValueError("Invalid rotated directions")
        result["aligned"] = image(adjusted)
    for y in range(0,h,BLOCK):
        for x in range(0,w,BLOCK):
            q = np.s_[y:y+BLOCK,x:x+BLOCK]
            data = dict(x=x,y=y,w=group[q].shape[1],h=group[q].shape[0],
                        values=pack(normal[q],z[q],group[q]))
            result["tiles"][f"{x//BLOCK}-{y//BLOCK}"] = sealed(cache,data)
    return result


def build(base_file="profile-study.json"):
    solver,pins,_,token,plan = start("feather")
    parent = read(HERE/base_file)
    book = read_build(BANK,parent["report"])
    study = book["front"]
    if (study["samples"]!=token or study["sensors"]["source"]!=pins["image.png"] or
            study["sensors"]["size"]!=list(SIZE) or "nativeMaps" in study):
        raise ValueError("Different source image or sample set")
    cache,raw_cache = Cache(HOME,False),Cache(BANK,False)
    first,_,meta = read_view(solver.spec)
    body = solver.standard
    view = read_front(solver.spec).view
    with np.load(solver.folder/"fields.npz",allow_pickle=False) as data:
        n,z = data["normal"],data["pointmap"][...,2]
        torso_n,torso_z = data["normal_crop"],data["pointmap_crop"][...,2]
    groups,centre = classify(body.foreground,first.foreground,first.normal[...,2],z,body.valid)
    if not np.allclose(body.z[body.valid],(centre-z[body.valid])*meta["depthScale"],rtol=0.,atol=1.e-7):
        raise ValueError("Different depth calibration")
    items = {"frame":publish(cache,raw_cache,[0,0,*SIZE],n,z,groups)}
    torso = read(solver.folder/"fields.json")["regions"]["_crop"]["box"]
    # The torso field supplies a diagnostic rather than a local score.
    items["torso"] = publish(cache,raw_cache,torso,torso_n,torso_z,np.full(torso_z.shape,7,"uint8"))
    stats = {}
    local = directions(solver,plan)
    fits = study["pairs"]["fans"][study["choice"]]["crops"]
    with np.load(solver.folder/"samples/samples.npz",allow_pickle=False) as archive:
        arrays = {task+suffix:archive[task+suffix] for suffix,_ in REGIONS.values()
                  for task in ("normal","pointmap")}
    for name,(suffix,_) in REGIONS.items():
        aligned,rotation,box = local[name]
        found,_,_,mask,*_ = crop_pair(solver.folder,arrays,plan["jobs"],suffix)
        if (box!=found or box!=fits[name]["box"] or rotation!=fits[name]["rotation"] or
                int(mask.sum())!=fits[name]["count"]):
            raise ValueError("Different close-up or rotation")
        cut = np.where(mask,0,6).astype("uint8")
        item = publish(cache,raw_cache,box,arrays["normal"+suffix],
                       arrays["pointmap"+suffix][...,2],cut,aligned)
        inside = window(groups.shape,box)
        fine = window(view.z.shape,box)
        item["body"] = dict(size=[int(inside.any(axis=i).sum()) for i in [0,1]],
                            counts=counts(groups[inside]),visible=int(body.foreground[inside].sum()),
                            gridVisible=int(view.foreground[fine].sum()),gridValid=int(view.valid[fine].sum()))
        items[name] = item
        stats[name] = item["body"]
    study["nativeMaps"] = dict(photo=pins["image.png"],samples=token,block=BLOCK,reasons=REASONS,items=items)
    summary = dict(schema=1,photo=pins["image.png"],samples=token,fields=pins["fields.npz"],
                   body=items["frame"]["counts"],windows=stats,visible=int(body.foreground.sum()),
                   gridVisible=int(view.foreground.sum()),gridValid=int(view.valid.sum()))
    return dict(parent,report=sealed(raw_cache,book)),summary


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    pin,stats = build()
    for name,value in ((PIN,pin),(SUMMARY,stats)):
        if args.check:
            if read(HERE/name)!=value:
                raise ValueError("Different sensor maps for "+name)
        else:
            atomic(front.DEST/name,encode(value))
    print("http://127.0.0.1:5204/sculpt/?walk="+pin["report"]+"&run="+pin["choice"])
