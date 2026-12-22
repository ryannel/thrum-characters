"""Native depth, normal and slope controls for one shared front workspace."""
import argparse
from pathlib import Path
import cv2
import numpy as np

from h3_front_resolution import (SIZES, FOLDER, PHOTO, direct, field, unpad, native, resize,
    register, original, other_david, level, energy, reversed_edges, MIRROR, PIN, audit)
from h3_front_observe import (angle, unit, distribution, front, interior, HERE, RUN, read, encode, atomic)
from h3_front_nano import BANK, results
from h3_colour import exclude, pigment
from h3_publish import bank

INPUT_PIN=HERE/"front-fields.json"


def paired_raw(offset=0):
    """Same rays in two separate predictions, two columns apart in the decoder.

    The inputs are exact integer rolls through black padding, excluding the
    padding afterwards. An integer shift is undone by slicing. Average the
    two canonical point estimates at each ray. Never mix neighbouring rays.
    """
    if offset not in (0,1):
        raise ValueError("Check shift pair")
    a,b=["fp32" if i==0 else f"dx{i}" for i in [offset,offset+2]]
    return (unpad("pointmap5_"+a)+unpad("pointmap5_"+b))*.5


def paired(offset=0):
    return paired_raw(offset)[:,:,2],direct("5_fp32")[1]


def camera_slopes(z,scale):
    """Unit vectors from opposing immediate neighbours on the native grid."""
    if z.ndim!=2 or min(z.shape)<3 or not (np.isfinite(scale) and scale>0):
        raise ValueError("Need one 2D range and a pixel scale")
    dy,dx=np.gradient(z)
    return unit(np.dstack((-scale*dx,scale*dy,np.ones_like(z))))


def obj_mask(pixels,cutoff):
    return pixels.max(axis=2)>cutoff


def blue_test(photo,n):
    v=photo.view
    core=interior(v.valid,8)
    raw=resize(n,core.shape)
    out={}
    for k,m in (("coverage",core&pigment(photo.rgb)),("clear",core&~exclude(photo.rgb))):
        length=np.linalg.norm(raw[m],axis=1)
        out[k]=dict(length=round(float(np.median(length)),5),
                    outside10=int((np.abs(length-1)>.1).sum()),
                    direction=distribution(angle(raw[m],v.normal[m])))
    return out


def google_maps():
    def png(key):
        return cv2.imread(str(BANK/key/"image.png"),cv2.IMREAD_COLOR)[:,:,::-1]
    return png("depth"),png("normal")


def google_check(photo,base):
    record=results()
    if any(v["status"]!="received" or v["size"]!=[3328,4992] for v in record["results"].values()):
        raise ValueError("Need the original returned pair")
    d,g=google_maps()
    shape=photo.view.z.shape
    gray=d.mean(axis=2,dtype=np.float32)
    fit,same=register(-gray,base.view)
    # The proposal requested red on the left. Never correct a wrong axis silently.
    axes=(g.astype("f")/127.5-1)*MIRROR
    ref=photo.view.foreground
    md=resize(obj_mask(d,12),shape)
    mn=resize(obj_mask(g,32),shape)
    def overlap(a,b):
        return dict(iou=round(float((a&b).sum()/(a|b).sum()),7),
                    missing=int((b&~a).sum()),outside=int((a&~b).sum()))
    core=resize(interior(base.view.valid,8),gray.shape)
    slope=camera_slopes(gray/448,base.view.camera.scale*len(gray)/len(base.view.z))
    samples=core&resize(~exclude(photo.rgb),gray.shape)
    match=distribution(angle(slope[samples],axes[samples]))
    del slope
    return dict(**record,depth=overlap(md,ref),normal=overlap(mn,ref),pair=overlap(md,mn),
                declaredMmPerLevel=round(1000/448,5),fit=fit.round(8).tolist(),toOriginal=same,
                uniqueGreen=int(np.unique(d[:,:,1][core]).size),slopeOwn=match,**blue_test(photo,axes))


def pair_check(base):
    core=resize(interior(base.view.valid,8),(1024,682))
    rows={}
    for i in (0,1):
        xyz=paired_raw(i)
        item=native(*paired(i),base.view)
        item["point"]=[energy(c,core) for c in xyz.transpose(2,0,1)]
        item["x"]=reversed_edges(xyz[:,:,0],core)
        rows[str(i)]=item
    return rows


def audit_inputs():
    evidence=read(PIN)
    if audit()!=evidence["receipt"]:
        raise ValueError("Recheck front sensors")
    p,base=front(),original()
    return dict(schema=1,source=PHOTO,paired=pair_check(base),google=google_check(p,base))


def maps(chosen):
    """Keep normal RGB in the same display convention as the existing sculpt."""
    if chosen=="nano":
        d,g=google_maps()
        return -d.mean(axis=2,dtype=np.float32),None,obj_mask(d,12)
    if chosen=="dual":
        return (*paired(),None)
    if chosen=="david":
        return (*other_david(),None)
    if chosen=="small":
        return (*direct("1_fp32"),None)
    if chosen=="mono":
        return field("mono2016_fp32"),None,None
    if chosen=="raw":
        return (*direct("5_fp32"),None)
    return (*level(int(chosen[1:])),None)


SENSORS={
    "raw":("Sapiens 5B","One pass","Canonical XYZ and unit normals at the decoder before resizing. The diagonal grooves are already present here."),
    "dual":("Paired 5B","Two passes","Move the same input two columns in its padding. Shift back by indexing and average XYZ at each corresponding ray. The normal prediction is the unchanged first pass."),
    "s1536":("5B · 1.5K","Full frame","The closest agreement on held head directions among the full-frame sizes tested. The depth pass still shows diagonal grooves."),
    "s2048":("5B · 2K","Full frame","More detail in the eyelids and hands. Compare slopes before trusting the extra samples."),
    "s4096":("5B · 4K","Full frame","A larger grid loses agreement with the same-image windows. Check the head, feet and fingers."),
    "small":("Sapiens 1B","One pass","The smaller checkpoint lacks the strong four-pixel diagonal pattern. The raw point grid still folds over itself."),
    "david":("DAViD","Joint fields","One joint prediction. A square input limits the resolution available for hands. Check the difference against the mirrored input in Details."),
    "mono":("DA3 Mono","Depth only","Relative depth from a different architecture. Slope is computed from its depth. There is no separate predicted normal map."),
    "nano":("Nano Banana","Two requests","Original provider PNGs. The blue patches were copied into the normal colours. The depth looks smooth at a distance but the native adjacent samples jump in steps.")
}


def normal_png(cache,n,mask):
    b=((n*MIRROR+1)*127.5).round().clip(0,255).astype("uint8")
    b[~mask]=0
    return bank.image(cache,b)


def measurements(chosen,evidence,checks):
    if chosen=="raw":
        return evidence["direct"]["5_fp32"]
    if chosen=="dual":
        return checks["paired"]["0"]
    if chosen=="nano":
        return checks["google"]
    code={"small":"s1","mono":"mono2016"}.get(chosen,chosen[1:] if chosen.startswith("s") else chosen)
    return evidence["rows"][code]


def publish_map(cache,base,chosen,item,*,fields=maps,labels=SENSORS):
    z,n,mask=fields(chosen)
    row=labels[chosen]
    if mask is None:
        mask=resize(base.view.foreground,z.shape)
    k=-1/448 if chosen=="nano" else item["fit"][0]
    h,w=z.shape
    scale=base.view.camera.scale*h/len(base.view.z)
    slopes=camera_slopes(z*k,scale)
    images={"slope":normal_png(cache,slopes,interior(mask,1))}
    del slopes
    if chosen=="nano":
        for key in ("depth","normal"):
            data=(BANK/key/"image.png").read_bytes()
            images[key]=cache.blob(data,"png")
            if images[key]!=item["results"][key]["sha256"]+".png":
                raise ValueError("Check original provider output")
    else:
        lo,hi=np.percentile(z[resize(interior(base.view.valid,2),z.shape)],[.2,99.8])
        y=((hi-z)*223/(hi-lo)+16).round().clip(1,255).astype(np.uint8)
        y[~mask]=0
        images["depth"]=bank.image(cache,y)
        if n is not None:
            images["normal"]=normal_png(cache,unit(n),mask)
    details={}
    if chosen=="nano":
        details.update({"Outline · depth":f'{100*item["depth"]["iou"]:.2f}%',
                        "Outline · normals":f'{100*item["normal"]["iou"]:.2f}%',
                        "Vector length · blue":f'{item["coverage"]["length"]:.3f}',
                        "Vector length · clear":f'{item["clear"]["length"]:.3f}',
                        "Depth increment":"2.23 mm per grey level",
                        "Calls · cost estimate":"2 · $0.408"})
    if "diagonal" in item:
        details["Four-pixel diagonal power"]=f'{100*item["diagonal"]:.2f}%'
    if "x" in item:
        details["Reversed horizontal edges"]=f'{item["x"]["reversed"]:,} / {item["x"]["edges"]:,}'
    if "slopeOwn" in item:
        details["Slope vs normal · median"]=f'{item["slopeOwn"]["median"]:.2f}°'
    if "mirrorDepth" in item:
        details["Mirrored depth · median"]=f'{item["mirrorDepth"]["medianMm"]:.2f} mm'
    if "mirrorNormal" in item:
        details["Mirrored normal · median"]=f'{item["mirrorNormal"]["median"]:.2f}°'
    details["Depth vs original · median"]=f'{item["toOriginal"]["medianMm"]:.2f} mm'
    return dict(label=row[0],short=row[1],note=row[2],width=w,height=h,images=images,detail=details)


def publish(checks):
    evidence=read(PIN)
    if checks["source"]!=PHOTO or evidence["receipt"]["source"]!=PHOTO:
        raise ValueError("Mismatched sensor bank")
    cache=bank.Cache(bank.BANK,False)
    rows={}
    base=original()
    for chosen in SENSORS:
        rows[chosen]=publish_map(cache,base,chosen,measurements(chosen,evidence,checks))
        print(chosen,rows[chosen]["width"],rows[chosen]["height"],flush=True)
    return dict(order=list(rows),items=rows,source=PHOTO)


def attach(report,panel):
    cache=bank.Cache(bank.BANK,False)
    current=read(bank.REVIEW/(report["report"]+".json"))
    current["front"]["sensors"]=panel
    return dict(report,report=Path(cache.blob(encode(current),"json")).stem)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    checks=audit_inputs()
    sensors=publish(checks)
    report=read(HERE/"front-review.json")
    pin=attach(report,sensors)
    row=dict(checks=checks,review=pin)
    if args.check:
        if row!=read(INPUT_PIN):
            raise ValueError("Changed inputs or review")
    else:
        atomic(RUN/INPUT_PIN.name,encode(row))
    print("http://127.0.0.1:5204/sculpt/?walk="+pin["report"]+"&run="+pin["run"]+
          "&page=inputs&sensor=nano&field=normal&peer=depth")


if __name__=="__main__":
    main()
