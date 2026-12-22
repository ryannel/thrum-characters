"""Observe a covered front at four integer offsets and two fields of view.

Only the input padding moves. All preprocessing records stay in native
coordinates. The wider windows are a stability check, never solver inputs.
"""
import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from h3 import digest, write, SIZE, HERE
from h3_sensors import boxes

SCRIPT = "h3_capture_samples.py"
WORKER = (SCRIPT,"h3_sensors.py","h3_front_sensor.py","h3_front_native.py","h3_native_windows.py")
SLOTS = ("_head","_hand","_other","_footA","_footB")


def plan(folder, image, maps):
    from h3_native_windows import expand
    record = json.loads((folder/"fields.json").read_bytes())
    if (digest(folder/"image.png")!=image or record["image"]!=image or
            digest(folder/"fields.npz")!=maps or record["sha256"]!=maps or
            record["view"]!="front" or record["models"]!=digest(HERE/"h3-turn-models.json")):
        raise ValueError("Check existing front and fields")
    with np.load(folder/"fields.npz",allow_pickle=False) as fields:
        regions = boxes(SIZE,fields["pose"])
    jobs = {}
    for h in (1024,1536):
        jobs["normal"+str(h)] = dict(task="normal",height=h,box=None,dx=0)
    for dx in range(4):
        jobs["pointmap"+str(dx)] = dict(task="pointmap",height=1024,box=None,dx=dx)
    for key in SLOTS:
        box = list(regions[key])
        for task in ("normal","pointmap"):
            jobs[task+key] = dict(task=task,height=1024,box=box,dx=0)
        jobs["held"+key] = dict(task="normal",height=1024,box=expand(box),dx=0)
    return dict(image=image,maps=maps,jobs=jobs,models=record["models"],
                code={k:digest(HERE/k) for k in WORKER})


def shape(job):
    h = job["height"]
    return (h,h*3//4 if job["box"] else 2*(h//3),3)


def verify(dest, expected):
    info = json.loads((dest/"samples.json").read_bytes())
    path = dest/"samples.npz"
    if (info["plan"]!=expected or info["sha256"]!=digest(path) or
            set(info["items"])!=set(expected["jobs"])):
        raise ValueError("Check source, plan and numerical return")
    with np.load(path,allow_pickle=False) as data:
        if sorted(data.files)!=sorted(expected["jobs"]):
            raise ValueError("Wrong sensor set")
        for key,row in expected["jobs"].items():
            value = data[key]
            item = info["items"][key]
            if (value.shape!=shape(row) or value.dtype!=np.float32 or not np.isfinite(value).all()
                    or item["array"]!=hashlib.sha256(value.tobytes()).hexdigest()
                    or not 0 < item["seconds"] < 3600 or len(item["input"])!=64):
                raise ValueError("Different numerical result "+key)
    return info["sha256"]


def run(folder, spec):
    import torch
    import torch.nn.functional as F
    from h3_fields import load
    from h3_front_sensor import plan as sensors, tensor
    from h3_front_native import fingerprint, move, support
    if not torch.cuda.is_available() or os.environ.get("HF_HUB_OFFLINE")!="1":
        raise RuntimeError("Only run on the prepared worker with local weights")
    dest = folder/"samples"
    dest.mkdir()
    with Image.open(folder/"image.png") as original:
        img = original.convert("RGB")
    if img.size!=SIZE:
        raise ValueError("Different grid")
    torch.manual_seed(12345)
    torch.backends.cuda.matmul.fp32_precision="ieee"
    torch.backends.cudnn.conv.fp32_precision="ieee"
    arrays = {}
    info = dict(plan=spec,items={},torch=torch.__version__,gpu=torch.cuda.get_device_name())
    for task in ("normal","pointmap"):
        proc,model = load(task)
        for key,row in spec["jobs"].items():
            if row["task"]!=task:
                continue
            start = time.monotonic()
            h,dx = row["height"],row["dx"]
            if row["box"]:
                proc.size = dict(height=h,width=h*3//4)
                x = proc(img.crop(row["box"]),return_tensors="pt")["pixel_values"]
                left = 0
            else:
                x = tensor(img,proc,sensors()["full"+str(h)])
                left,right = support(x)
                if left+right+x.shape[-2]//3*2!=x.shape[-1] or dx>right:
                    raise ValueError("Check the registered black padding")
                x = move(x,(dx,0))
            if tuple(x.shape)!=(1,3,h,h*3//4) or x.dtype!=torch.float32:
                raise ValueError("Check model inputs")
            with torch.inference_mode():
                out = model(pixel_values=x.to("cuda"))
                value = out.pointmaps if task=="pointmap" else F.normalize(out.normals,dim=1,eps=1.e-8)
                a = value[0].permute(1,2,0)[:,left+dx:left+dx+shape(row)[1]]
                if a.dtype!=torch.float32 or tuple(a.shape)!=shape(row) or not torch.isfinite(a).all():
                    raise ValueError("Invalid field "+key)
                data = arrays[key] = a.cpu().contiguous().numpy()
                del a,value,out
            info["items"][key] = dict(input=fingerprint(x),array=hashlib.sha256(data.tobytes()).hexdigest(),
                                      seconds=round(time.monotonic()-start,4))
            print("Measured",key,info["items"][key]["seconds"],flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    np.savez(dest/"samples.npz",**arrays)
    info["sha256"] = digest(dest/"samples.npz")
    write(dest/"samples.json",info)
    print("Verified",verify(dest,spec),flush=True)
    print("FINISHED",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("image")
    cli.add_argument("fields")
    args=cli.parse_args()
    if (not args.name.isalnum() or Path.cwd()!=Path("/root/orla") or HERE!=Path.cwd()
            or os.environ.get("THRUM_OFFLINE")):
        raise RuntimeError("Only on the verified worker")
    with Path("gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        folder=HERE/args.name
        run(folder,plan(folder,args.image,args.fields))
