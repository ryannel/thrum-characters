"""Audit maps against withheld windows of the same photograph and colour edges."""
import argparse
import cv2
import numpy as np
from PIL import Image

import h3_photo_maps as photo
from h3_photo_maps import OUT, mosaic, read, BASE, NAMES, quantiles, standard, fresh
from h3_photo_normals import fit
from h3_colour import pigment
from h3_arc_probe import sample, contrast


def controls(mask,kind):
    spec,records = photo.measures(kind)
    for name,row in sorted(spec["windows"].items()):
        if row["reserve"]:
            yield name,fresh(mask,name,spec,records,kind)
    if kind=="normal":
        labels = read(BASE/"samples/samples.json")["plan"]["jobs"]
        with np.load(BASE/"samples/samples.npz",allow_pickle=False) as data:
            for name,key in NAMES.items():
                slot = "held"+key
                yield name,photo.sensor(mask,slot,labels[slot]["box"],data[slot],"normal")


def grid(t):
    """Odd blocks, 12-pixel guard from outline, same block at both ends."""
    y,x = np.indices(t.support.shape)
    core = cv2.erode(t.mass,np.ones((25,25),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>.99
    interior = core & ((x//96+y//96)%2==1)&(x%96>=6)&(x%96<90)&(y%96>=6)&(y%96<90)
    return interior


def read_grid(r,t,vec=True):
    """Read the native map at the centres of the independent check crop."""
    x,y,a,b = t.box
    h,w = t.support.shape
    u,v = np.meshgrid(((np.arange(w,dtype="f")+.5)*((a-x)/w)+x-.5),
                      ((np.arange(h,dtype="f")+.5)*((b-y)/h)+y-.5))
    # A full photo is < 32k on both axes. Preserve float source precision.
    z = cv2.remap(r,u,v,cv2.INTER_LINEAR)
    return mosaic.unit(z) if vec else z


def changes(estimate,target,tests,distance):
    def chords(q):
        return np.concatenate([(np.roll(q,-distance,axis=k)[tests]-np.roll(q,distance,axis=k)[tests]) for k in (0,1)])
    a,b = chords(estimate).astype(float),chords(target).astype(float)
    ref = np.linalg.norm(b)
    mag = np.linalg.norm(a)
    err = np.linalg.norm(a-b)
    return dict(cos=round(float(np.sum(a*b)/max(ref*mag,1.e-12)),6),
                ratio=round(float(mag/ref),6),relativeError=round(float(err/ref),6))


def conditions():
    with Image.open(BASE/"image.png") as original:
        colour = pigment(original.convert("RGB"))
    _,labels,stats,centres = cv2.connectedComponentsWithStats(colour.astype("uint8"))
    keep = sorted((i for i in range(1,len(stats)) if stats[i,-1]>=5000),key=lambda i:centres[i,1])
    if len(keep)!=3:
        raise ValueError("Check colour regions")
    for k,i in zip(("left","right","lower"),sorted(keep[:2],key=lambda i:centres[i,0])+keep[2:],strict=True):
        x,y,a,b = map(int,stats[i,:4])
        origin = x-60,y-60
        yield k,origin,labels[y-60:y+b+60,x-60:x+a+60]==i


def edges(fields,mask):
    result = {k:{} for k in fields}
    for side,(a,b),mark in conditions():
        # Restrict to full support without allocating a second full-size mask.
        i,j,_,_,_ = sample(mark,1.,mask[b:b+len(mark),a:a+mark.shape[1]],(0,0))
        for key,r in fields.items():
            result[key][side] = contrast(r[i+b,j+a])
    return result


def compare(methods):
    mask = photo.source()
    base = standard(mask,"1024")
    values = {key:np.load(OUT/key/"normal.npy",mmap_mode="r") for key in methods}
    result = {k:dict(field=photo.sha(OUT/k/"normal.npy"),audit={},edges=e) for k,e in edges(values,mask).items()}
    for name,t in controls(mask,"normal"):
        rot,_ = fit(base,t)
        target = t.values@rot.T
        core = grid(t)
        for key,r in values.items():
            pred = read_grid(r,t)
            if np.linalg.norm(pred[core],axis=1).min()<.99:
                raise ValueError("Missing subject under a comparison point")
            stats = dict(count=int(core.sum()),angle=quantiles(mosaic.angles(pred[core],target[core])),
                         four=changes(pred,target,core,2),twelve=changes(pred,target,core,6))
            result[key]["audit"][name] = stats
        print(name,*[(k,round(v["audit"][name]["angle"][0],2),
                              round(v["audit"][name]["four"]["cos"],3),
                              round(v["audit"][name]["four"]["ratio"],3)) for k,v in result.items()],flush=True)
    for k,q in result.items():
        print(k,[(j,r["large"],r["severe"]) for j,r in q["edges"].items()])
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("methods",nargs="+")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    for key,report in compare(args.methods).items():
        photo.write_report(OUT/key/"normal-checks.json",report)
