"""Compare colour-dependent Sapiens2 predictions in the original camera."""
import argparse
import copy
from types import SimpleNamespace
import cv2
import numpy as np
from PIL import Image

from h3 import digest, write, SEED, DESIGN
from h3_publish import bank, INDEX, ROOT, prepare_frame
from h3_metrics import byte, unit
from h3_probe import signature,control,KINDS,spot
from h3_colour import pigment, broad


# Both inputs to each pair are real model evaluations.
PAIRS=[
    ("Repeat","source","repeat","Same pixels again. Checks numerical repeatability."),
    ("Blue","source","blue","Added a flat dark blue disk on clear skin, preserving local variation in brightness."),
    ("Grey","source","grey","Same disk and same linear luminance as the dark blue mark, in neutral grey."),
    ("Tint","source","bright","Added a light blue tint with the original skin's luminance at each pixel."),
    ("Hue","grey","blue","Dark blue versus neutral grey at the same luminance. Both already contain the disk."),
    ("Coverage","source","neutral","Changed only the existing opaque blue areas to equally dark neutral grey. Edge contrast remains."),
    ("Filtered","source","filtered","Same dark blue disk as Blue. Apply the gradual field filter only at that disk and compare with the original predictions on clear skin. Both existing opaque coverings stay untouched.")
]


def compare(n0,z0,n1,z1,region,stable,span):
    """Residual after fitting global depth scale and offset off the intervention."""
    scale,offset=np.linalg.lstsq(np.c_[z1[stable],np.ones(stable.sum())],z0[stable],rcond=None)[0]
    if not .25<float(scale)<4 or span<=0 or region.sum()<50:
        raise ValueError("Check probe registration or region")
    delta=np.abs(scale*z1+offset-z0)/span
    # atan2 remains accurate when the model returns the exact same vector.
    x=unit(n0).astype(float)
    y=unit(n1).astype(float)
    turn=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(x,y),axis=2),np.sum(x*y,axis=2)))
    def stats(r):
        return dict(n=int(r.sum()),normal=round(float(np.median(turn[r])),4),
                    normal90=round(float(np.percentile(turn[r],90)),4),
                    depth=round(float(100*np.median(delta[r])),4),
                    depth90=round(float(100*np.percentile(delta[r],90)),4))
    return dict(boundary=stats(region),away=stats(stable)),turn,delta


def evaluate(cache,book,name):
    base=ROOT/name
    pins=book["files"][name]
    record=book["probes"][name]
    if any(digest(base/f)!=record[f] for f in ("probe.npz","probe.json")):
        raise ValueError("Restore the probe archive")
    proof=bank.read(base/"probe.json")
    if (proof["fields"]!=pins["fields.npz"] or proof["image"]!=pins["image.png"]
            or proof["sha256"]!=record["probe.npz"]):
        raise ValueError("Wrong baseline for this control")
    frame=prepare_frame(cache,name,pins,book)
    crop=bank.read(base/"fields.json")["regions"]["_crop"]
    x,y,r,b=crop["box"]
    with Image.open(base/"image.png") as original:
        img=original.crop((x,y,r,b)).resize(tuple(crop["input"]),Image.Resampling.LANCZOS)
    pictures={"source":img,"blue":spot(img)}
    for k in KINDS:
        change,error=control(img,k)
        if signature(change)!=proof["controls"][k]["pixels"] or abs(error-proof["controls"][k]["maxLinearError"])>1e-8:
            raise ValueError("Probe input pixels differ")
        pictures[k]=change
    with np.load(base/"fields.npz",allow_pickle=False) as data:
        n={"source":data["normal_crop"],"blue":data["normal_control"]}
        z={"source":data["pointmap_crop"][:,:,2],"blue":data["pointmap_control"][:,:,2]}
    with np.load(base/"probe.npz",allow_pickle=False) as data:
        for k in KINDS:
            n[k],z[k]=data["normal_"+k],data["pointmap_"+k]
    rgb=np.asarray(img.resize(tuple(crop["size"])))
    fg=((np.ptp(rgb,axis=2)>22)|(rgb.mean(2)<157))&(n["source"][:,:,2]>.1)
    fg=cv2.erode(fg.astype('uint8'),np.ones((7,7),np.uint8)).astype(bool)
    ink=pigment(rgb)
    def distance(mask):
        return cv2.distanceTransform(mask.astype("uint8"),cv2.DIST_L2,5)
    border=distance(ink)-distance(~ink)
    yy,xx=np.indices(fg.shape)
    target=np.hypot(xx-.5*fg.shape[1],yy-.53*fg.shape[0])/fg.shape[1]
    if ink[target<.06].any() or np.mean(fg[target<.06])<.98:
        raise ValueError("Additional mark needs a clear patch")
    span=np.ptp(np.percentile(z["source"][fg],(1,99)))
    # Isolate the processing of the extra disk. Passing a classification map
    # prevents any changes to the other coverage from entering registration.
    classes=np.zeros_like(rgb)
    classes[target<.05]=[0,0,180]
    changed=SimpleNamespace(z=z["blue"],normal=n["blue"],valid=fg)
    z["filtered"],n["filtered"]=broad(classes,changed)
    pictures["filtered"]=pictures["blue"]
    refs={k:bank.image(cache,np.asarray(v)) for k,v in pictures.items()}
    result={}
    for title,first,last,note in PAIRS:
        area=fg&((abs(border)<=3) if last=="neutral" else (np.abs(target-.05)<.004))
        stable=fg&((border<-40) if last=="neutral" else (target>.11))
        stats,dn,dz=compare(n[first],z[first],n[last],z[last],area,stable,span)
        if last=="neutral":
            for key,part in (("upper",yy<.525*len(yy)),("lower",yy>=.525*len(yy))):
                stats[key]=compare(n[first],z[first],n[last],z[last],area&part,stable,span)[0]["boundary"]
        def heat(array,scale):
            a=cv2.applyColorMap(byte(array/scale),cv2.COLORMAP_INFERNO)[:,:,::-1].copy()
            a[~fg]=18
            return bank.image(cache,a)
        f=copy.deepcopy(frame)
        f["images"]={"colour":refs[last],"before":refs[first],"control":heat(dn,12),"controlZ":heat(dz,.05)}
        f["placement"]={k:[x,y,r-x,b-y] for k in f["images"]}
        f["thumb"]=bank.image(cache,np.asarray(pictures[last].resize((111,148))))
        f["box"]=[x,y,r-x,b-y]
        f["note"]=note
        f["probe"]=dict(stats,fieldHash=record["probe.npz"],inputs=[signature(pictures[a]) for a in (first,last)])
        for k in ("control","edge","camera","light","focusEyes","maps"):
            f.pop(k,None)
        result[title]=f
    return result


def publish(names,pin=False):
    book=bank.read(INDEX)
    if pin:
        for name in names:
            record={f:digest(ROOT/name/f) for f in ("probe.npz","probe.json")}
            if book.setdefault("probes",{}).setdefault(name,record)!=record:
                raise ValueError("Different intervention already pinned")
    cache=bank.Cache(bank.BANK,False)
    updates={}
    for name in names:
        frames=evaluate(cache,book,name)
        code="sensitivity"+("48" if name=="active48" else "4")
        role="h3-"+code
        title="Orla · "+("48 MP" if name=="active48" else "first sheet")+" · colour controls"
        data=dict(name="orla",role=role,kind="body",h3Study=title,frames=frames,
                  views=list(frames),inputs={"seed":SEED,"design":DESIGN},stats={},
                  finding="Same camera and exact saved input. Only the marked colours change. No new H3 generation.")
        # Rebuild the first six-view reports for their original marked URLs.
        original={k:f for k,f in frames.items() if k!="Filtered"}
        cache.blob(bank.encode(dict(data,frames=original,views=list(original))),"json")
        ident=cache.blob(bank.encode(data),"json").split(".")[0]
        updates[role]=dict(title="H3 · "+title,key=ident,views=data["views"],kind="body")
        print(code,ident)
    if pin:
        write(INDEX,book)
    with bank.updating(bank.REVIEW/"catalog.json") as catalog:
        catalog["orla"].update(updates)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pin",action="store_true")
    args=cli.parse_args()
    publish(["direct4_front","active48"],args.pin)
