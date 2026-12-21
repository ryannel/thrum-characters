"""What reaches the geometry models from one high-resolution full-body image?"""
import argparse
import copy
from contextlib import ExitStack
import re
import cv2
import numpy as np
from PIL import Image

from h3_publish import bank, INDEX, ROOT, NAMES, prepare_frame, h3
from h3_colour import detail_boxes
from h3_metrics import byte, unit, angle
from h3_feather import register


def sample(array,box,shape,size):
    """Align the pixel centres of full-field predictions to a crop of the same photo."""
    x,y,r,b=box
    iy,ix=np.indices(shape,dtype=np.float32)
    xx=((ix+.5)*((r-x)/shape[1])+x)*(array.shape[1]/size[0])-.5
    yy=((iy+.5)*((b-y)/shape[0])+y)*(array.shape[0]/size[1])-.5
    return cv2.remap(array,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def support(n,z):
    # No RGB gate. The source outline is an independent sanity check on
    # coverage. Ignore inverted, out-of-range and background predictions.
    eligible=(n[:,:,2]>.055)&np.isfinite(z)&(z>0)
    if eligible.sum()<100:
        return np.zeros_like(z,dtype=bool)
    return eligible&(np.abs(z-np.median(z[eligible]))<.85)


def check(one,two,rgb):
    a=rgb.astype("int16")
    reference=(a[:,:,0]-a[:,:,2]>18)&(a[:,:,0]-a[:,:,1]>4)
    reference=cv2.morphologyEx(reference.astype("uint8"),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)).astype(bool)
    n,z=one
    p,q=two
    near=support(n,z)
    local=support(p,q)
    def score(mask):
        return round(float((mask&reference).sum()/max(1,(mask|reference).sum())),4)
    both=near&local&reference
    both=cv2.erode(both.astype("uint8"),np.ones((9,9),np.uint8)).astype(bool)
    d=dict(whole=score(near),local=score(local),common=int(both.sum()),normal=None,relative=None)
    if both.sum()>200:
        dn=angle(n[both],p[both])
        d["normal"]=round(float(np.median(dn)),2)
        span=np.ptp(np.percentile(z[both],(1,99)))
        fit=np.linalg.lstsq(np.c_[q[both],np.ones(both.sum())],z[both],rcond=None)[0]
        if span>1e-5 and fit[0]>0:
            err=np.median(np.abs(fit[0]*q[both]+fit[1]-z[both]))
            d["relative"]=round(float(err/span),4)
    return d,near,local,reference


def fields(cache,n,z,mask):
    if mask.sum()>100:
        lo,hi=np.percentile(z[mask],(1,99))
    else:
        lo,hi=0,1
    grey=byte((hi-z)/max(1e-6,hi-lo))
    vector=byte(n*.5+.5)
    for img in (grey,vector):
        img[~mask]=18
    return bank.image(cache,grey),bank.image(cache,vector)


def report(cache,book,job,*,limbs=False):
    pins=book["files"][job]
    source=prepare_frame(cache,job,pins,book,current=True)
    label=NAMES[source["study"]["view"]]
    base=ROOT/job
    boxes=bank.read(base/"fields.json")["regions"]
    result={}
    with np.load(base/"fields.npz",allow_pickle=False) as data, Image.open(base/"image.png") as original, ExitStack() as stack:
        n,z=unit(data["normal"]),data["pointmap"][:,:,2]
        targets = detail_boxes(original.size,data["pose"])
        extra = {}
        if limbs:
            from h3_local_relief import extra as validate
            extra = validate(job,bank.read(INDEX.with_name("h3-sensors.json"))[job])
            tiles = stack.enter_context(np.load(base/'tiles.npz',allow_pickle=False))
            targets.update({k:v['box'] for k,v in extra.items()})
        for suffix,box in targets.items():
            region = extra[suffix] if suffix in extra else boxes[suffix]
            source_data = tiles if suffix in extra else data
            x,y,r,b=box
            if (list(box)!=region["box"] or region["input"]!=[r-x,b-y] or
                    region["size"]!=[768,1024]):
                raise ValueError("Check registered native windows")
            local=unit(source_data["normal"+suffix]),source_data["pointmap"+suffix][:,:,2]
            shape=local[1].shape
            whole=unit(sample(n,box,shape,original.size)),sample(z,box,shape,original.size)
            rgb=original.crop(box).convert("RGB")
            stats,m1,m2,outline=check(whole,local,np.asarray(rgb.resize(tuple(region["size"]),Image.Resampling.LANCZOS)))
            # The predictor returns normals and pointmap values even for
            # the studio wall. Keep that failure measurable and inspectable.
            # Restrict the regular display and its depth range to the image.
            z1,n1=fields(cache,*whole,m1&outline)
            z2,n2=fields(cache,*local,m2&outline)
            _,raw1=fields(cache,*whole,m1)
            _,raw2=fields(cache,*local,m2)
            d=copy.deepcopy(source)
            d["box"]=[x,y,r-x,b-y]
            d["images"]=dict(colour=bank.image(cache,np.asarray(rgb)),normal=n1,depth=z1,nearNormal=n2,nearDepth=z2,
                             fullContext=raw1,cropContext=raw2)
            d["placement"]={k:d["box"] for k in d["images"]}
            d["thumb"]=bank.image(cache,np.asarray(rgb.resize((111,148))))
            d["window"]=dict(stats,box=list(box),native=[r-x,b-y],pixels=[
                round((r-x)*z.shape[1]/original.width),round((b-y)*z.shape[0]/original.height)])
            for k in ("edge","camera","focusEyes","blue","light","control"):
                d.pop(k,None)
            name=label+" "+({"_other":"other hand","_footA":"foot A","_footB":"foot B"}.get(suffix,suffix[1:]))
            d["note"]="Same photo. Whole-frame fields resampled to this region versus an independent prediction on only this crop. Check the visible features before using either."
            result[name]=d
            print(name,d["window"])
    return result


def publish():
    book=bank.read(INDEX)
    cache=bank.Cache(bank.BANK,False)
    frames={}
    for job in book["local48"]:
        frames.update(report(cache,book,job))
    register(cache,frames,"local48","Single-frame face and hand",
             "No new photograph. Each pair uses the identical area of one source image. Compare the features and the outline. Agreement is not anatomical ground truth.")


def windows(name,jobs=None,*,limbs=False):
    """Same-photo detail. Require original pixels and separate crop predictions."""
    book = bank.read(INDEX)
    groups = book.setdefault("nativeWindows",{})
    if not jobs:
        limbs = name in book.get("limbWindows",[])
    if not re.fullmatch("orbit[A-Z][A-Za-z0-9]{0,20}",name):
        raise ValueError("Invalid name for native-window comparison")
    if jobs and (name in book["published"] or name in groups):
        raise ValueError("Choose a new comparison name")
    cache = bank.Cache(bank.BANK,False)
    frames = {}
    for job in jobs or groups[name]:
        if job not in book["files"] or not re.fullmatch("[a-z][a-z0-9_]{0,40}",job):
            raise ValueError("Expected a pinned photograph")
        pair = report(cache,book,job,limbs=limbs)
        if set(frames)&set(pair):
            raise ValueError("Pick one image per camera")
        frames.update(pair)
    seeds = " / ".join(map(str,sorted({h3.job_seed(f["study"]) for f in frames.values()})))
    title = "Head, hands and feet" if limbs else "Head and hand detail"
    area = "head, hand or foot" if limbs else "head or hand"
    key = register(cache,frames,name,title+" · "+name.removeprefix('orbit'),
                   f"One photograph per view. Compare the full-frame field with a separate prediction on its original {area} pixels. Overlap can include background and hidden joints. Neither estimate establishes pore geometry.",
                   seed=seeds)
    if jobs:
        # Preserve other comparison updates made while windows were built.
        current=bank.read(INDEX)
        if name in current["published"] or any(current['files'][j]!=book['files'][j] for j in jobs):
            raise ValueError("Input changed while preparing windows")
        current.setdefault("nativeWindows",{})[name]=jobs
        if limbs:
            current.setdefault("limbWindows",[]).append(name)
        current["published"][name]=key
        h3.write(INDEX,current)
    elif key!=book["published"][name]:
        raise ValueError("Native detail comparison changed")
    return key


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--chapter")
    cli.add_argument("--limbs",action="store_true",help="Include verified second-hand and foot predictions")
    cli.add_argument("--pin",nargs="+")
    args=cli.parse_args()
    if args.chapter:
        windows(args.chapter,args.pin,limbs=args.limbs)
    elif args.pin:
        cli.error("--pin requires --chapter")
    else:
        publish()
