"""Publish registered single-frame and window diagnostics to the shared viewer."""
import argparse
import numpy as np
from h3_front_observe import (unit, interior, HERE, RUN, read, encode, atomic, front)
from h3_front_maps import normal_png, attach, bank
from h3_front_resolution import resize
from h3_phase_audit import (full,local,forward,pointmap,normals,window_z,PIN as AUDIT,
                            files,repeat,BANK)
from h3 import digest

PIN=HERE/"front-phase-maps.json"
FRAMES={
    "one":(1024,1,"Single · 1K","One pass","One-pixel slopes show diagonal ridges in the unmodified depth."),
    "two":(1024,2,"Pair · 1K","Two passes","Two positions suppress the four-pixel ridges but leave steps between neighbouring rays."),
    "four":(1024,4,"Full · 1K","Four passes","Average the same ray from four positions. Normals stay fixed across the first three tests."),
    "middle":(1536,4,"Full · 1.5K","Four passes","Inspect the eye, lip line and finger gaps. The normal is the two-pass full-frame estimate."),
    "large":(2048,4,"Full · 2K","Four passes","The denser field resolves stronger turns. Compare their position with the two windows.")
}


def make(cache,z,n,k,scale,mask):
    slopes=forward(z.astype(float)*k,scale)
    core=interior(mask,1)
    core[-1]=False
    core[:,-1]=False
    sample=z[interior(mask,5)]
    lo,hi=np.percentile(sample,[1,99])
    if not hi>lo or not k<0:
        raise ValueError("Check relative range")
    depth=((hi-z)*223/(hi-lo)+16).round().clip(1,255).astype("uint8")
    depth[~mask]=0
    return dict(slope=normal_png(cache,slopes,core),normal=normal_png(cache,unit(n),mask),
                depth=bank.image(cache,depth))


def metrics(item):
    d={"Centre vs normal":f'{item["centred"]["median"]:.2f}°',
       "Triangle vs normal":f'{item["triangle"]["median"]:.2f}°',
       "Triangle · 95th":f'{item["triangle"]["p95"]:.2f}°'}
    if "x" in item:
        d["Reversed edges"]=f'{item["x"]["reversed"]:,} / {item["x"]["edges"]:,}'
    if "mirrorDepth" in item:
        d["Depth on reflection"]=f'{item["mirrorDepth"]["medianMm"]:.2f} mm'
        d["Triangle on reflection"]=f'{item["mirrorTriangle"]["median"]:.2f}°'
    return d


def window_maps(cache,photo,name,box,context,scores,controls):
    if context:
        box=local.expand(box)
    x,y,r,b=box
    n=local.array(name,"context" if context else "base")
    z=window_z(name,context)
    a=scores["windows"][name]["4"]
    w=controls["rows"][name]
    fit=a["context"] if context else a
    scale=photo.view.camera.scale*full.SHAPE[1]/len(photo.view.z)*len(z)/(b-y)
    mask=full.sample(photo.view.foreground.astype("f"),box,z.shape,full.SHAPE)>.5
    mask[:,-3:]=False
    anchor=w["change"]["crop"]
    detail={} if context else metrics(a)
    detail.update({"Depth vs whole":f'{fit["held"]["medianMm"]:.2f} mm',
                   "Depth vs other crop":f'{a["repeat"]["medianMm"]:.2f} mm',
                   "Two crops · normals":f'{anchor["pre"]["median"]:.2f}°',
                   "Two crops · direction change":str(anchor["chords"]["2"]["cosine"]),
                   "1.5K vs wide · direction change":str(w["change"]["frame1536"]["chords"]["2"]["cosine"])})
    images=make(cache,z,n,fit["fit"][0],scale,mask)
    return dict(images=images,detail=detail,box=[x,y,r-x,b-y],width=z.shape[1],height=len(z))


def panel(scores,controls):
    photo=front()
    cache=bank.Cache(bank.BANK,False)
    rows={}
    for key,(h,count,label,short,note) in FRAMES.items():
        z=pointmap(h,count=count)[:,:,2]
        n=normals(h)
        stats=scores["frame"][str(h)][str(count)]
        scale=photo.view.camera.scale*h/len(photo.view.z)
        images=make(cache,z,n,stats["fit"][0],scale,resize(photo.view.foreground,z.shape))
        rows[key]=dict(images=images,width=z.shape[1],height=h,label=label,
                       short=short,note=note,detail=metrics(stats))
    for key,label,context,note in (
        ("tile","Crop",False,"Select a hand, foot or the head under Focus. The crop sits on its original pixels."),
        ("wide","Wider crop",True,"The same region with 25% more context. This window stays out of the fit.")):
        regions={k:window_maps(cache,photo,k,box,context,scores,controls) for k,box in local.BOXES.items()}
        rows[key]=dict(label=label,short="Same photo",note=note,windows=regions)
    return dict(order=list(rows),items=rows,size=list(full.SHAPE),source=full.PHOTO,
           explanation="Slopes show the triangle to the right and below each depth sample. A centred slope skips the middle sample. Depth contrast is relative to each view. Errors are medians unless labelled. The direction change compares short normal differences on held pixels after correcting for tilt. A cosine of one means aligned changes.")


def publish():
    result=read(AUDIT)
    frames=read(local.PIN)
    files()
    crop=local.check(local.BANK)
    repeat.check(BANK/"odd",crop)
    if (result["control"]!=digest(local.PIN) or result["source"]!=full.PHOTO
            or frames["receipt"]!=digest(local.BANK/"report.json")
            or any(digest(BANK/k/"report.json")!=v for k,v in result["inputs"].items())):
        raise ValueError("Check measurements and receipts")
    return dict(schema=1,measurement=digest(AUDIT),
                review=attach(read(HERE/"front-review.json"),panel(result,frames)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=publish()
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Different phase review")
        print("Verified",PIN)
    else:
        atomic(RUN/PIN.name,encode(evidence))
    print("http://127.0.0.1:5204/sculpt/?walk="+evidence["review"]["report"]+
          "&run=balanced&page=inputs&sensor=four&peer=slope&against=two&field=slope")
