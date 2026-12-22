"""Inspect whole and torso field responses at opaque cover edges, offline."""
import argparse
from pathlib import Path
from urllib.parse import urlencode

import cv2
import numpy as np
from PIL import Image

from h3_framed_review import HOME, URL, bank, portrait, pin, atomic, encode
from h3_source_fields import plan, verify_return
from h3_metrics import channels, unit, byte, boundary, subject_range, angle
from h3_colour import pigment

PIN=Path(__file__).with_name("cover-evidence.json")
SOURCES={"studio":"ca59e72e905d551c8f10cd44085df2d60c623e01214f38cc842008aabde64e1d",
         "feather":"993a0eb47b9a842abaaf2da899cca0e4e82dcb8b5ab97954b1d6ce6f5f8b8dbd",
         "panel":"55214ce2894438c06cefb47bd93408869d19c1764bb2e6331d2e569371fe8972",
         "flush":"c479e87a7669bfc1d9bac6ab7eae73ba87cb125e8f29c858f69cce02f6e9b71d"}


def regions(blue, *, continuous=False):
    """Split at the empty row between the top and the lower cover."""
    _,labels,stats,centres=cv2.connectedComponentsWithStats(blue.astype("uint8"))
    ids=[k for k in range(1,len(stats)) if stats[k,4]>=100]
    if len(ids)!=3 and not (continuous and len(ids)==2):
        raise ValueError("Check coverage and colour separation")
    ids.sort(key=lambda i:centres[i,1])
    top,base=ids[:-1],ids[-1]
    if any(stats[i,1]+stats[i,3]>=stats[base,1] for i in top):
        raise ValueError("Overlapping cover rows")
    top.sort(key=lambda i:centres[i,0])
    y=np.arange(len(labels))[:,None]
    # Keep only the upper arc of the lower component, away from leg creases.
    pelvis=labels==base
    upper_edge=(y==np.argmax(pelvis,axis=0)[None,:]) & pelvis
    parts={"Upper":labels==top[0]} if len(top)==1 else {"Left":labels==top[0],"Right":labels==top[1]}
    return dict(parts,Waist=upper_edge,Lower=pelvis & ~upper_edge)


def chords(n,z,blue,body,*,parts=None):
    """Sample raw fields, never the display colours. Smooth only the mask direction."""
    result={}
    if parts is None:
        parts=regions(blue)
    for label,region in parts.items():
        samples=[]
        row=boundary(n,z,blue,body,label,region,samples=samples)
        if not row:
            result[label]=None
            continue
        _,_,i,j=samples[0]
        used=body[i,j].all(axis=0)
        i,j=i[:,used],j[:,used]
        if i.shape[1]<30:
            result[label]=None
            continue
        turns=angle(n[i[::2],j[::2]],n[i[1::2],j[1::2]])
        steps=np.abs(z[i[::2],j[::2]]-z[i[1::2],j[1::2]])
        def contrast(group):
            edge=group[1]
            sides=(group[0]+group[2])*.5
            return dict(edge=round(float(np.median(edge)),5),
                        nearby=round(float(np.median(sides)),5),
                        excess=round(float(np.median(edge-sides)),5),
                        ratio=round(float(np.median(edge)/max(1e-8,np.median(sides))),3),
                        p90=round(float(np.percentile(edge-sides,90)),5))
        result[label]=dict(count=i.shape[1],turn=contrast(turns),depth=contrast(steps))
    return result


def display(cache,photo,frame,arrays,fields):
    """Add the two registered maps and a fixed-gain view of depth differences."""
    eyes=frame["focusEyes"]
    with Image.open(photo) as original:
        working=original.resize((1364,2046),Image.Resampling.LANCZOS)
        channels(cache,frame,working,arrays,fields,photo,current=True)
        frame["focusEyes"]=eyes
        data={}
        for suffix,channel in [("","slope"),("_crop","nearSlope")]:
            region=fields["regions"][suffix or "full"]
            rgb=np.asarray(original.crop(region["box"]).resize(tuple(region["size"]),Image.Resampling.LANCZOS))
            z=arrays["pointmap"+suffix][:,:,2]
            n=unit(arrays["normal"+suffix])
            mask=subject_range(rgb,z,n)
            blue=pigment(rgb)
            data[suffix or "full"]=chords(n,z,blue,mask)
            # Same gain for both fronts. Only display adjacent measurements.
            dy,dx=np.gradient(z)
            vec=unit(np.dstack((-500*dx,500*dy,np.ones_like(z))))
            img=byte(.5+.5*vec)
            img[~cv2.erode(mask.astype("uint8"),np.ones((3,3),np.uint8)).astype(bool)]=18
            frame["images"][channel]=bank.image(cache,img)
            frame["placement"][channel]=frame["placement"]["nearDepth" if suffix else "depth"]
    frame["coverChecks"]=data


def register(cache,name,previous):
    job,record,_,folder=plan(name)
    digest=verify_return(record,folder)
    if digest!=SOURCES[name]:
        raise ValueError("Check saved observations")
    source=bank.read(pin(name))
    row=portrait.record(source["view"])
    frame=row["frames"]["Front"]
    if (frame["source"]!=record["sha256"] or frame["graph"]!=record["graph"]
            or source["photo"]!=record["sha256"] or source["approved"] or source["lock"]):
        raise ValueError("Check the original front")
    meta=bank.read(folder/"fields.json")
    with np.load(folder/"fields.npz",allow_pickle=False) as arrays:
        display(cache,folder.parent/"image.png",frame,arrays,meta)
    frame["maps"]=digest
    entry=row["scanFront"]["comparison"]
    entry["others"]=previous.copy()
    view=cache.blob(bank.encode(row),"json").split(".")[0]
    return dict(view=view,source=source["view"],label=entry["label"],maps=digest,
                seconds=meta["seconds"],checks=frame["coverChecks"],control=frame["control"],
                ranges=frame["ranges"],approved=False)


def links(a,b):
    def make(region,l,r,*,both=False,**options):
        return URL+"&"+urlencode(dict(a=a if both else b,b=b,u="Front",v="Front",
                                       region=region,l=l,r=r,**options))
    both=a!=b
    return dict(body=make("Fit","colour","normal"),chest=make("Neckline","colour","nearNormal"),
                waist=make("Waist","nearSlope","nearNormal"),torso=make("Torso","nearDepth","nearNormal"),
                spot=make("Waist","controlZ","control"),full=make("Fit","depth","normal"),
                paired=make("Fit","colour","colour",both=both),
                upper=make("Neckline","nearNormal","nearNormal",both=both),
                lower=make("Waist","nearNormal","nearNormal",both=both),
                slopes=make("Waist","nearSlope","nearSlope",both=both),
                depth=make("Torso","nearDepth","nearDepth",both=both),
                compare=make("Torso","normal","nearNormal"))


def run(check):
    cache=bank.Cache(bank.BANK,False)
    reports,urls,previous={},{},[]
    for name in SOURCES:
        record=register(cache,name,previous)
        reports[name]=record
        key=record["view"]
        urls[name]=links(previous[0]["key"] if previous else key,key)
        previous.insert(0,dict(key=key,label=record["label"]))
        print(name,key)
    if check and bank.read(PIN)!=reports:
        raise ValueError("Different maps or measurements")
    atomic(HOME/PIN.name,encode(reports))
    atomic(HOME/"cover-links.json",encode(urls))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    run(cli.parse_args().check)
