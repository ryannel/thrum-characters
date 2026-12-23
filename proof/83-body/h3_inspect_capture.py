"""Audit one returned colour, normal and point map bundle before any fit.

The optional outline is a binary mask on the native photograph or a registered
grid. Default to the study's colour silhouette. Neither route writes an image.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from h3 import digest
from h3_outline import silhouette
from h3_map_inspection import topology,errors,contrasts,field_health
from depth import matte


def islands(support,inside):
    """Report interior holes separately from omissions connected to the outside."""
    if support.dtype!=bool or inside.dtype!=bool or inside.shape!=support.shape or inside.ndim!=2:
        raise ValueError("Check coverage on the native sensor grid")
    lost=inside&~support
    _,labels,boxes,_=cv2.connectedComponentsWithStats(lost.astype("uint8"),connectivity=4)
    boundary=cv2.dilate((~inside).astype("uint8"),np.ones((3,3),"uint8")).astype(bool)
    outer=np.unique(labels[boundary])
    enclosed=np.setdiff1d(np.arange(1,len(boxes)),outer)
    marked=sorted((boxes[k].tolist() for k in enclosed),key=lambda r:-r[-1])
    return dict(omitted=int(lost.sum()),outside=int((support&~inside).sum()),
                interior=len(marked),largestXYWHCount=marked[:5])


def sensor(rgb,check,record,n,p):
    box=record["box"]
    a,b,c,d=box
    if (not (0<=a<c<=rgb.shape[1] and 0<=b<d<=rgb.shape[0])
            or n.shape!=p.shape or n.ndim!=3 or n.shape[-1]!=3 or
            list(n.shape[:2][::-1])!=record["size"] or not np.isfinite(p).all()):
        raise ValueError("Check registered boxes, point coordinates and native field resolution")
    status=field_health(check,n,p[...,2],box)
    area=cv2.resize(check.alpha[b:d,a:c],tuple(record["size"]),interpolation=cv2.INTER_AREA)>=128
    if not area.any():
        raise ValueError("No visible subject in a supplied window")
    norms=np.linalg.norm(n,axis=-1)
    keep=(norms>=.01)&(p[...,2]!=0)
    inside=keep&area
    if not inside.any():
        raise ValueError("Missing subject measurements")
    facing=n[...,2]/np.maximum(norms,1e-8)
    status.update(size=record["size"],box=box,
                  normalLength=np.percentile(norms[inside],[1,50,99]).round(5).tolist(),
                  depth=np.percentile(p[...,2][inside],[1,50,99]).round(6).tolist(),
                  rawGaps=islands(inside,area),
                  ifRejectSteep=islands(inside&(facing>.16),area))
    return status


def inspect(folder,outline=None):
    info=json.loads((folder/"fields.json").read_bytes())
    image,fields=folder/"image.png",folder/"fields.npz"
    if digest(image)!=info["image"] or digest(fields)!=info["sha256"]:
        raise ValueError("The fields and exposure must belong to the same saved return")
    w,h=info["regions"]["full"]["size"]
    with Image.open(image) as original:
        if info["regions"]["full"]["box"]!=[0,0,*original.size]:
            raise ValueError("Different colour frame")
        picture=original.convert("RGB")
        if outline is None:
            prior=silhouette(np.asarray(picture.resize((w,h),Image.Resampling.LANCZOS)))
        else:
            with Image.open(outline) as file:
                prior=np.asarray(file.convert("L"))>=128
        rgb=np.asarray(picture)
    check=matte.trace(rgb,prior)
    scan=matte.scans(rgb,check.previous)
    clear=scan.clear
    if not clear.any():
        raise ValueError("No clear edges for this background")
    updated=check.alpha>=128
    metrics={}
    for key,mask in (("original",check.previous),("photographic",updated)):
        metrics[key]=dict(topology=topology(mask),edge=errors(scan.errors(mask)[clear]))
    with np.load(fields,allow_pickle=False) as data:
        for name,region in info["regions"].items():
            suffix="" if name=="full" else name
            metrics[name]=sensor(rgb,check,region,data["normal"+suffix],data["pointmap"+suffix])
    problems=[]
    for name in info["regions"]:
        layer=metrics[name]
        if layer["bad"]:
            problems.append(f"Missing field values inside {name}")
        if layer["ifRejectSteep"]["interior"]:
            problems.append(f"Steep-angle exclusion opens interior holes in {name}")
    if metrics["original"]["edge"]["p95Px"]>2.:
        problems.append("Inspect original outline displacements above two photo pixels")
    if metrics["photographic"]["edge"]["p95Px"]>2.:
        problems.append("Inspect remaining ambiguous crossings before using a new mask")
    return dict(photo=info["image"],fields=info["sha256"],view=info["view"],review=problems,
                clear=int(clear.sum()),scans=int(len(clear)),**contrasts(scan,clear),measurements=metrics)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--outline",type=Path)
    cli.add_argument("--strict",action="store_true",help="Exit 2 on review findings for a scripted intake")
    args=cli.parse_args()
    result=inspect(args.folder,args.outline)
    print(json.dumps(result,indent=2))
    if args.strict and result["review"]:
        raise SystemExit(2)
