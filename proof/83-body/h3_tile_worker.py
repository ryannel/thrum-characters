"""Run only the two pinned dense predictors on one covered front on RunPod.

First write the independent normals. Start the depth predictor only after
the normal arrays and their manifest have verified. Never retry a forward.
"""
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

from h3_tile_plan import PHOTO, MODELS, SIZE, INPUT, offsets


TASKS = ("normal","pointmap")
PIP = ("transformers==5.27.1","torch==2.16.0","torchvision==0.29.2",
       "safetensors==0.8.0","pillow==13.0.0","scipy==1.18.1")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def setup():
    def download(task):
        entry = read("models.json")[task]
        home = Path("weights")/task
        home.mkdir(parents=True)
        for file,digest in entry["files"].items():
            path = home/file
            url = "https://huggingface.co/"+entry["repo"]+"/resolve/"+entry["revision"]+"/"+file
            sp.run(["curl","-fsSL","--proto","=https","--max-time","1200",url,"-o",str(path)],check=True)
            if sha(path)!=digest:
                raise ValueError("Check pinned model "+file)
            print("Verified",task,file,flush=True)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(download,k) for k in TASKS]
        sp.run([sys.executable,"-m","pip","install","--no-cache-dir","-q",*PIP],check=True)
        for job in jobs:
            job.result()
    import torch
    from transformers import AutoModelForNormalEstimation, AutoModelForPointmapEstimation, AutoImageProcessor
    if not torch.cuda.is_available():
        raise ValueError("GPU required")
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    print("READY",flush=True)


def schedule(spec,task):
    for name,row in spec["windows"].items():
        yield name,row,False
        if task=="normal" and row["level"]=="part":
            yield name+"_flip",row,True


def verify(home,spec,task):
    import numpy as np
    record = read(home/"measurements.json")
    jobs = list(schedule(spec,task))
    if (record["plan"]!=spec or record["task"]!=task or record["gpu"]!="NVIDIA A40" or
            not record["torch"].startswith("2.16.0") or record["transformers"]!="5.27.1" or
            record["pillow"]!="13.0.0" or set(record["items"])!={s[0] for s in jobs}):
        raise ValueError("Mismatched sensor session")
    for key,row,flip in jobs:
        path = home/(key+".npz")
        info = record["items"][key]
        steps = offsets(task,row)
        form = (len(steps),*INPUT[::-1])+((3,) if task=="normal" else ())
        if (info["flipped"]!=flip or info["offsets"]!=[list(s) for s in steps] or
                info["file"]!=sha(path) or not 0<info["seconds"]<1000 or
                len(info["input"])!=64 or len(info["raw"])!=len(steps)):
            raise ValueError("Changed sensor coordinates "+key)
        with np.load(path,allow_pickle=False) as data:
            a = data["field"]
            if (a.dtype!=np.float32 or a.shape!=form or not np.isfinite(a).all() or
                    any(hashlib.sha256(z.tobytes()).hexdigest()!=h for z,h in zip(a,info["raw"],strict=True))):
                raise ValueError("Invalid prediction "+key)
    return record


def shifted(x,dx,dy):
    """Integer translation with replicated borders. Do not wrap the hand."""
    import torch.nn.functional as F
    left,top = max(0,dx),max(0,dy)
    w,h = INPUT
    pad = F.pad(x,(left,max(0,-dx),top,max(0,-dy)),mode="replicate")
    return pad[:,:,top-dy:top-dy+h,left-dx:left-dx+w].contiguous()


def predict(spec,task,img):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    import PIL
    from transformers import AutoImageProcessor, AutoModelForNormalEstimation, AutoModelForPointmapEstimation
    root = Path(task)
    root.mkdir()
    proc = AutoImageProcessor.from_pretrained(Path("weights")/task,local_files_only=True)
    proc.size = dict(height=INPUT[1],width=INPUT[0])
    auto = AutoModelForNormalEstimation if task=="normal" else AutoModelForPointmapEstimation
    net = auto.from_pretrained(Path("weights")/task,local_files_only=True,dtype=torch.float32).eval().to("cuda")
    record = dict(plan=spec,task=task,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                  transformers=transformers.__version__,pillow=PIL.__version__,items={})
    with torch.inference_mode():
        for key,row,flip in schedule(spec,task):
            start = time.monotonic()
            tensor = proc(img.crop(row["box"]),return_tensors="pt")["pixel_values"]
            if flip:
                tensor = tensor.flip(-1)
            if tensor.shape!=(1,3,*INPUT[::-1]) or tensor.dtype!=torch.float32:
                raise ValueError("Wrong sensor grid")
            steps = offsets(task,row)
            arrays = []
            for dx,dy in steps:
                out = net(pixel_values=shifted(tensor,dx,dy).to("cuda"))
                v = (F.normalize(out.normals,dim=1,eps=1.e-8)[0].permute(1,2,0)
                     if task=="normal" else out.pointmaps[0,2])
                if v.dtype!=torch.float32 or not torch.isfinite(v).all():
                    raise ValueError("Invalid "+task+" prediction")
                arrays.append(v.cpu().contiguous().numpy())
                del v,out
            file = root/(key+".npz")
            np.savez_compressed(file,field=np.stack(arrays))
            seconds = round(time.monotonic()-start,5)
            record["items"][key] = dict(input=hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
                raw=[hashlib.sha256(v.tobytes()).hexdigest() for v in arrays],
                file=sha(file),flipped=flip,offsets=[list(s) for s in steps],seconds=seconds)
            print(task,key,len(steps),seconds,flush=True)
    (root/"measurements.json").write_text(json.dumps(record,sort_keys=True,indent=2)+"\n")
    verify(root,spec,task)
    print("VERIFIED",task,flush=True)


def run():
    import torch
    from PIL import Image
    if os.getenv("HF_HUB_OFFLINE")!="1" or not torch.cuda.is_available():
        raise RuntimeError("Only on the prepared worker")
    spec = read("plan.json")
    if (spec["image"]!=PHOTO or spec["sourceModels"]!=MODELS or spec["retries"]!=0 or
            spec["models"]!=read("models.json") or sha("image.png")!=PHOTO or
            any(sha(p)!=v for p,v in spec["code"].items())):
        raise ValueError("Mismatched worker")
    with Image.open("image.png") as original:
        img = original.convert("RGB")
    if img.size!=SIZE:
        raise ValueError("Wrong photo size")
    torch.manual_seed(12345)
    torch.backends.cuda.matmul.fp32_precision="ieee"
    torch.backends.cudnn.conv.fp32_precision="ieee"
    for task in TASKS:
        predict(spec,task,img)
        gc.collect()
        torch.cuda.empty_cache()
    print("FINISHED",flush=True)


if __name__=="__main__":
    {"setup":setup,"run":run}[sys.argv[1]]()
