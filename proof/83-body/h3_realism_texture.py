"""Native source repeatability. Do the paper and skin share a pixel grid?"""
import argparse
import itertools
import json

import cv2
import numpy as np
from PIL import Image

import h3_realism as job
from h3_realism_review import atomic, bank, key, verify, detail, subtle, plain
from h3_front_bias import contrast

# All windows start on a 16 px boundary. The first is used only for the
# periodic prediction and is spatially disjoint from the other windows.
AREAS=dict(fit=(896,384,512,512),paper=(4224,448,512,512),
           forehead=(2672,448,320,192),left=(2592,928,112,96),right=(2960,928,112,96),
           palm=(928,4304,112,96),thigh=(2208,4720,192,192))
PERIODS=(2,4,8,16,32)
FIRST="e02db4f6e639dcf2352505937ceacdea7d3ea85382aee24987a6b793133626e9"
SECOND="24381dded62ba4d1d5062c4bf2ba237bd5eceb73f428bdf3dffccebfd366e2cf"
THIRD="d3bf3ad951d56bfd5077c24134d8298dba2637b0e46c2054a6f322e768ed5650"


def windows(path):
    def patch(name,x,y,w,h):
        # One-pixel halo so the four-sample contrast never wraps an edge.
        rgb=np.asarray(im.crop((x-1,y-1,x+w+1,y+h+1))).astype(float)
        if name in ("fit","paper"):
            if np.percentile(rgb,5)<155 or np.percentile(np.ptp(rgb,axis=2),95)>36:
                raise ValueError("Check clear wall")
        elif np.percentile(rgb[:,:,0]-rgb[:,:,2],5)<18:
            raise ValueError("Check clear skin in "+name)
        return contrast(rgb[:,:,1],1)[1:-1,1:-1]
    with Image.open(path/"image.png") as im:
        return {k:patch(k,*box) for k,box in AREAS.items()}


def grid(train,test,period):
    """Mean response at each phase on one wall. Evaluate only the opposite wall."""
    h,w=train.shape
    if train.shape!=test.shape or h%period or w%period or np.var(test)==0:
        raise ValueError("Check disjoint grid windows")
    tile=train.reshape(h//period,period,w//period,period).mean((0,2))
    error=test-np.tile(tile,(h//period,w//period))
    return dict(rms=round(float(np.sqrt(np.mean(tile**2))),4),
                gain=round(1-float(np.mean(error**2)/np.mean((test-test.mean())**2)),4))


def shifts(first,other):
    """Exact same pixels in the first image. No wrapping or fitted translation."""
    if first.shape!=other.shape or min(first.shape)<=32:
        raise ValueError("Check native sample dimensions")
    p=first[16:-16,16:-16]
    h,w=p.shape
    def corr(dx,dy):
        a,b=16+dx,16+dy
        q=other[b:b+h,a:a+w]
        value=np.corrcoef(p.ravel(),q.ravel())[0,1]
        if not np.isfinite(value):
            raise ValueError("Check local variance")
        return float(value)
    def offset(d):
        return round(float(np.mean([corr(dx,dy) for dx,dy in ((d,0),(0,d),(-d,0),(0,-d))])),4)
    return {"0":round(corr(0,0),4),**{str(d):offset(d) for d in (1,2,4,8,16)}}


def diagnose(frames):
    blocks={label:windows(path) for label,path in frames.items()}
    paper={name:{str(d):grid(a["fit"],a["paper"],d) for d in PERIODS} for name,a in blocks.items()}
    pairs={a+"-"+b:{k:shifts(blocks[a][k],blocks[b][k]) for k in AREAS if k!="fit"}
           for a,b in itertools.combinations(blocks,2)}
    return dict(areas=AREAS,paper=paper,pairs=pairs)


def opening(warm):
    """Look for a continuous gap even if the original centreline misses it."""
    if warm.ndim!=2 or warm.dtype!=bool or min(warm.shape)<3:
        raise ValueError("Check skin mask")
    if not warm[:,[0,-1]].all():
        raise ValueError("Check skin at both edges")
    _,labels=cv2.connectedComponents((~warm).astype("uint8"),connectivity=4)
    shared=np.intersect1d(labels[0],labels[-1])
    ids=shared[shared!=0]
    if not len(ids):
        return dict(width=0)
    if len(ids)>1:
        raise ValueError("Check multiple openings")
    widths=[]
    for row in labels==ids[0]:
        spans=np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2)
        i,j=max(spans,key=lambda pair:pair[1]-pair[0])
        widths.append((int(j-i),int(i)))
    y=min(range(len(widths)),key=lambda i:widths[i][0])
    w,x=widths[y]
    return dict(width=w,xy=[x,y])


def extras(path):
    """Post hoc checks after the second retake. Both boxes use native pixels."""
    with Image.open(path/"image.png") as im:
        neck=np.asarray(im.crop((2712,1436,2944,1628)))[:,:,1]
        rgb=np.asarray(im.crop((2700,4470,2940,4640))).astype("int16")
    warm=(rgb[:,:,0]-rgb[:,:,2]>18)&(rgb[:,:,0]-rgb[:,:,1]>6)
    gap=opening(warm)
    if gap["width"]:
        gap["xy"]=(np.array(gap["xy"])+[2700,4470]).tolist()
    return dict(neck=detail(neck),verticalFour=detail(neck.T)["four"],thigh=gap)


def replay(last):
    """Rebuild the measurements through the selected retake in capture order."""
    frames=dict(original=job.ORIGINAL)
    series=(("retake",job,FIRST),("subtle",subtle,SECOND),("plain",plain,THIRD))
    for label,worker,pin in series:
        path=job.HOME/worker.NAME
        spec=verify(path,worker.NAME)
        frames[label]=path
        if worker is last:
            break
    else:
        raise ValueError("Unknown retake")
    report=diagnose(frames)
    if last is not job:
        report["extras"]={k:extras(v) for k,v in frames.items()}
    if key(report)!=pin:
        raise ValueError("Check original grid measurements")
    atomic(job.HOME/(spec["prefix"]+"texture.json"),bank.encode(report))
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--subtle",dest="last",action="store_const",const=subtle,
                      help="Include the second prompt and neck check")
    mode.add_argument("--plain",dest="last",action="store_const",const=plain,
                      help="Include all three prompts and the same neck check")
    cli.set_defaults(last=job)
    report=replay(cli.parse_args().last)
    print(key(report),json.dumps(report,indent=2))
