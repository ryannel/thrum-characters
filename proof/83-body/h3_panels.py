"""Exact source pixels from a single approved-for-testing turnaround. No scaling."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from PIL import Image
from h3 import digest, write, HERE
from h3_block import VIEWS


def bounds(image,layout):
    w,h=image.size
    rgb=np.asarray(image.convert("RGB"),np.int16)
    occupied=((np.ptp(rgb,axis=2)>28)|(rgb.mean(2)<143)).sum(0)
    # Choose the closest clear column to each nominal gutter.
    gaps=[0]
    for i in range(1,len(layout)):
        x=round(w*i/len(layout))
        radius=round(.18*w/len(layout))
        xs=np.arange(x-radius,x+radius+1)
        ok=xs[occupied[xs]<.008*h]
        if not len(ok):
            raise ValueError(f"No clear gutter at {i}")
        gaps.append(int(ok[np.abs(ok-x).argmin()]))
    gaps.append(w)
    return [[a,0,b,h] for a,b in zip(gaps,gaps[1:])]


def extract(image,box):
    cell=image.crop(box).convert("RGB")
    # Keep the 2:3 aspect expected by the full-body measurement path.
    unit=max((cell.width+1)//2,(cell.height+2)//3)
    result=Image.new("RGB",(2*unit,3*unit),"white")
    position=((result.width-cell.width)//2,(result.height-cell.height)//2)
    result.paste(cell,position)
    return result,position


def split(sheet):
    path=HERE/sheet
    meta=json.loads((path/"receipt.json").read_bytes())
    spec=meta["study"]
    if spec["view"]!="sheet" or spec.get("source") not in {"signed","direct"} or digest(path/"image.png")!=meta["sha256"]:
        raise ValueError("Check original sheet")
    with Image.open(path/"image.png") as original:
        layout=spec["layout"]
        if len(set(layout))!=len(layout):
            raise ValueError("Duplicate view")
        for view,box in zip(layout,bounds(original,layout),strict=True):
            dest=HERE/(sheet+"_"+view)
            dest.mkdir(exist_ok=True)
            image,position=extract(original,box)
            if (dest/"receipt.json").exists():
                if not np.array_equal(np.asarray(image),np.asarray(Image.open(dest/"image.png"))):
                    raise ValueError("Refusing to replace different cell")
                continue
            image.save(dest/"image.png")
            shutil.copyfile(path/"graph.json",dest/"graph.json")
            data=dict(meta,variant=dest.name,size=image.size,crop=box,sha256=digest(dest/"image.png"),
                      origin=dict(sheet=sheet,pixels=meta["sha256"],position=position),
                      study=dict(spec,view=view,angle=VIEWS[view],size=image.size))
            write(dest/"receipt.json",data)
            print(dest.name,box,image.size,flush=True)


if __name__=="__main__":
    for key in sys.argv[1:]:
        split(key)
