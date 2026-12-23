"""Join repeated normal measurements on the input photo, reserving five windows."""
import argparse
import time
import cv2
import numpy as np

import h3_photo_maps as photo
from h3_photo_maps import OUT, batches, fresh, quantiles, mosaic, standard
from h3_photo_normals import fit, blank, export

METHODS = ("nested","balanced")


def window(mask,name,row,spec,records):
    fields = [fresh(mask,name,spec,records)]
    if row["level"]=="part":
        fields.append(fresh(mask,name+"_flip",spec,records))
    elif row["level"]=="anchor":
        fields.append(standard(mask,name))
    return fields


def views(mask,base,spec,records):
    """Use a stable order even if the transfer manifest was sorted differently."""
    for name,row in sorted(spec["windows"].items()):
        if row["reserve"]:
            continue
        yield name,row,window(mask,name,row,spec,records)


def priority(x,y,box):
    """Independent windows get one vote at their own sampling density.

    Fade out measurements towards the edges of their picture, not towards
    the subject outline. No penalty for an image edge shared with the photo.
    """
    left,top,right,bottom = box
    gap = np.full(x.shape,float(right-left),"f")
    for value,step in ((left,x-left+.5),(top,y-top+.5),
                       (photo.SIZE[0]-right,right-x-.5),(photo.SIZE[1]-bottom,bottom-y-.5)):
        if value:
            np.minimum(gap,step,out=gap)
    return mosaic.smoothstep((gap/(right-left)-.03)/.21)


def register(mask,base,name,group,method):
    fields,info = [],[]
    anchor = None
    if method=="balanced" and name.startswith(("crown","face","digits","toes")):
        parent = ("hand"+name[-1] if name.startswith("digits") else
                  "foot"+name[-1] if name.startswith("toes") else "head")
        anchor = standard(mask,parent)
        r0,_ = fit(base,anchor)
    for local in group:
        r,meta = fit(base if anchor is None else anchor,local)
        if anchor is not None:
            r = r0@r
            meta["parent"] = parent
            meta["totalRotation"] = r.tolist()
        fields.append((local,r))
        info.append(meta)
    return fields,info


def observe(x,y,fields):
    vec = np.zeros((len(x),3),"f")
    total = np.zeros(len(x),"f")
    for field,r in fields:
        n,mass = field.read(x,y)
        w = mosaic.smoothstep(mass*3.)
        vec += (n@r.T)*w[:,None]
        total += w
    return mosaic.unit(vec),total/len(fields)


def combine(mask,home,method):
    base = standard(mask,"1024")
    spec,records = photo.measures("normal")
    out = blank(home,"normal",mask)
    count = np.zeros(mask.shape,"f")
    dominant = np.zeros(mask.shape,"uint8")
    top = np.zeros_like(count)
    stats = dict(measurements=photo.sha(photo.DEST/"normal"/"measurements.json"),
                 method=method,windows={},reserved=sorted(k for k,r in spec["windows"].items() if r["reserve"]))
    for index,(name,row,members) in enumerate(views(mask,base,spec,records),1):
        fields,info = register(mask,base,name,members,method)
        box = row["box"]
        px = (box[2]-box[0])/members[0].mass.shape[1]
        contributed = 0
        for x,y in batches(mask,box):
            n,weight = observe(x,y,fields)
            weight *= priority(x,y,box) * (2./px)**2
            if method=="balanced" and row["level"]=="anchor":
                weight *= 3.
            contributed += int((weight>0).sum())
            out[y,x] += n*weight[:,None]
            count[y,x] += weight
            pick = weight>top[y,x]
            top[y[pick],x[pick]] = weight[pick]
            dominant[y[pick],x[pick]] = index
        stats["windows"][name] = dict(index=index,level=row["level"],observations=info,
                                     contributing=contributed)
        print(name,contributed,flush=True)
    missing = np.zeros_like(mask)
    spread = np.zeros(mask.shape,np.uint16)
    for x,y in batches(mask):
        mass = count[y,x]
        vec = out[y,x]/np.maximum(mass,1.e-9)[:,None]
        use = mass<1.e-6
        if use.any():
            vec[use],rest = base.read(x[use],y[use])
            missing[y[use],x[use]] = rest<1.e-6
        # Chord dispersion across differently framed observations only.
        chord = np.sqrt(np.maximum(0.,2.-2.*np.linalg.norm(vec,axis=1)))
        spread[y,x] = np.rint(np.degrees(chord)*100).astype("uint16")
        out[y,x] = mosaic.unit(vec)
    stats["bodyFallback"] = int((mask&(count<1.e-6)).sum())
    stats["betweenDeg"] = quantiles(spread[mask]*.01)
    stats["dispersion"] = photo.save(home/"normal-spread.png",spread)
    stats["dominant"] = photo.save(home/"normal-window.png",dominant)
    return out,missing,stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("method",choices=METHODS)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    start = time.monotonic()
    mask = photo.source() if args.method=="nested" else photo.traced()
    home = OUT/args.method
    home.mkdir(exist_ok=True,parents=True)
    result = combine(mask,home,args.method)
    export(home,mask,*result)
    info = result[-1]
    print("Saved",home,info["field"],info["betweenDeg"],info["bodyFallback"],round(time.monotonic()-start,1))


if __name__=="__main__":
    main()
