"""Paired colour controls on the same pixels. CUDA is only needed for --measure."""
from pathlib import Path
import json
import sys
import time
import hashlib

import numpy as np
from PIL import Image

from h3 import digest, write, SERVER, HERE
from h3_colour import pigment, spot

LUMA = np.array([.2126,.7152,.0722])
KINDS = ("repeat","grey","bright","neutral")


def decode(a):
    s=a.astype(float)/255.
    return np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)


def encode(linear):
    x=np.clip(linear,0.,1.)
    s=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
    return np.rint(s*255).astype("uint8")


def control(img,kind):
    """No changes outside the selected mask. All original coverings stay opaque."""
    rgb=np.asarray(img).copy()
    if kind=="repeat":
        return img.copy(),0.
    if kind=="neutral":
        mask=pigment(rgb)
        expected=decode(rgb[mask])@LUMA
        rgb[mask]=encode(expected[:,None])
    else:
        marked=np.asarray(spot(img))
        mask=np.any(marked!=rgb,axis=2)
        if pigment(rgb)[mask].any():
            raise ValueError("Extra spot overlaps existing pigment")
        if kind=="grey":
            expected=decode(marked[mask])@LUMA
            rgb[mask]=encode(expected[:,None])
        elif kind=="bright":
            # Use a blue tint with the original per-pixel luminance.
            expected=decode(rgb[mask])@LUMA
            target=np.array([.03,.22,1.])
            lum=target@LUMA
            tint=np.where(expected[:,None]<lum,target*expected[:,None]/lum,
                          1.-(1.-target)*(1.-expected[:,None])/(1.-lum))
            rgb[mask]=encode(tint)
        else:
            raise ValueError(kind)
    error=float(np.max(abs(decode(rgb[mask])@LUMA-expected)))
    if error>.005:
        raise ValueError("Luminance changed too far")
    return Image.fromarray(rgb),error


def signature(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def measure(names):
    import fcntl
    import requests
    import torch
    from h3_fields import load,measure as predict,panels,LOCK
    lock=open("gpu.lock","a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not torch.cuda.is_available():
        raise ValueError("GPU required")
    base={}
    for name in names:
        folder=HERE/name
        f=json.loads((folder/"fields.json").read_bytes())
        if ((folder/"probe.json").exists() or f["view"]!="front" or
                f["sha256"]!=digest(folder/"fields.npz") or f["image"]!=digest(folder/"image.png")
                or f["models"]!=digest(LOCK)):
            raise ValueError("Expected untested pinned front")
        base[name]=dict(fields=f["sha256"],image=f["image"],controls={},seconds={},arrays={})
    requests.post(SERVER+"/free",json={"unload_models":True,"free_memory":True},timeout=15).raise_for_status()
    torch.manual_seed(12345)
    for task in ("normal","pointmap"):
        processor,model=load(task)
        for name,record in base.items():
            start=time.monotonic()
            folder=HERE/name
            with Image.open(folder/"image.png") as original:
                suffix,box,img,shape=list(panels(original))[-1]
            for k in KINDS:
                copy,error=control(img,k)
                record["controls"][k]=dict(pixels=signature(copy),maxLinearError=error)
                output=predict(processor,model,task,copy,shape)
                record["arrays"][task+"_"+k]=output if task=="normal" else output[:,:,2]
            record["seconds"][task]=round(time.monotonic()-start,3)
            print(name,task,record["seconds"][task],flush=True)
            if task=="pointmap":
                path=folder/"probe.npz"
                np.savez_compressed(path,**record.pop("arrays"))
                write(folder/"probe.json",dict(record,sha256=digest(path)))
        del model
        torch.cuda.empty_cache()
    print("FINISHED",flush=True)


if __name__=="__main__":
    if len(sys.argv)<3 or sys.argv[1]!="--measure":
        raise SystemExit("Measure named fronts on the pod only")
    measure(sys.argv[2:])
