"""One registered exposure. Vary sampling, decoder position or chroma in isolation.

Only the approved original is transferred. Control tensors live in memory.
Return raw float predictions only. There is no generative workflow here.
"""
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

from h3 import digest, write, HERE
from h3_front_sensor import tensor, plan, SOURCE, PHOTO
from h3_native_windows import SIZE, BOXES, verify_boxes
import h3_front_native as worker

FOLDER=SOURCE.parents[2]/"front-response"
SCRIPT="h3_front_response.py"
FILES=(*worker.EXTRA,"h3_native_windows.py",SCRIPT)
PARTS=("head","hand0","hand1")
DIVISORS=(8,4,2,1)
FRAMES=("base","flip","tint","hard","fade")
# Centre and radius in the 682 × 1,024 unpadded camera.
DISK=(312.,373.,24.)


def detail(box):
    a,b,c,d=box
    x=(a+c)//2-384
    y=(b+d)//2-512
    if not (a<=x<x+768<=c and b<=y<y+1024<=d):
        raise ValueError("Check detail window")
    return [x,y,x+768,y+1024]


def planned():
    """Each entry is one forward pass through a frozen 5B head."""
    jobs={}
    def add(part,variant,task,dx,dy,box=None,factor=1):
        key=f"{part}_{variant}_{task}_{dx}{dy}"
        if key in jobs:
            raise ValueError("Duplicate")
        jobs[key]=dict(part=part,variant=variant,task=task,shift=[dx,dy],box=box,factor=factor)
    for variant in FRAMES:
        add("frame",variant,"normal",0,0)
        if variant=="base":
            add("frame",variant,"normal",0,2)
        for y in range(4 if variant=="base" else 1):
            for x in range(4):
                add("frame",variant,"pointmap",x,y)
    for part in PARTS:
        box=list(BOXES[part])
        for divisor in DIVISORS:
            name="div"+str(divisor)
            add(part,name,"normal",0,0,box,divisor)
            if divisor==8:
                for dx in range(4):
                    add(part,name,"pointmap",dx,0,box,divisor)
        for variant in ("tight","mirror"):
            add(part,variant,"normal",0,0,detail(box))
        for dx in range(4):
            add(part,"tight","pointmap",dx,0,detail(box))
    return jobs


def probe(rgb,variant):
    """Numeric controls in the model's RGB input, without writing any pictures.

    Change only blue-dominant samples for the tint test. Hold linear
    luminance fixed. The added test spot is on clear skin, at a distance
    from the existing colour and outside the face and hand windows.
    """
    import numpy as np
    if rgb.shape!=(1024,682,3) or not np.isfinite(rgb).all():
        raise ValueError("Expected the unpadded sensor")
    out=rgb.copy()
    r,g,b=rgb.transpose(2,0,1)
    if variant=="tint":
        strength=np.clip(np.minimum((b-r-.02)/.13,(b-g-.02)/.07),0.,1.)
        select=strength>0
        data=rgb[select].astype(float).clip(0,1)
        linear=np.where(data<=.04045,data/12.92,((data+.055)/1.055)**2.4)
        luma=np.array([.2126,.7152,.0722])
        level=linear@luma
        green=np.array([.1,1.,.75])
        green[1]=(1.-green[0]*luma[0]-green[2]*luma[2])/luma[1]
        target=level[:,None]+(green-1.)*np.minimum(level,(1.-level)/(green[1]-1.))[:,None]
        mixed=linear+strength[select,None]*(target-linear)
        if np.max(abs(mixed@luma-level),initial=0)>1.e-6:
            raise ValueError("Luminance changed")
        out[select]=np.where(mixed<=.0031308,12.92*mixed,1.055*np.maximum(0.,mixed)**(1/2.4)-.055)
    elif variant in ("hard","fade"):
        y,x=np.ogrid[:len(rgb),:rgb.shape[1]]
        u,v,radius=DISK
        distance=np.hypot(x-u,y-v)/radius
        if ((b>r)&(distance<1.6)).any():
            raise ValueError("The added marker would touch existing pigment")
        amount=np.clip((1.-distance)*2,0,1)
        strength=(amount>0) if variant=="hard" else amount**2*(3.-2.*amount)
        select=strength>0
        data=rgb[select]
        target=data.mean(1)[:,None]*[.12,.36,.95]
        out[select]=data+strength[select,None]*(target-data)
    else:
        raise ValueError("Unknown chroma test")
    if not select.any() or not np.array_equal(out[~select],rgb[~select]):
        raise ValueError("Control escaped support")
    return out


def frame_inputs(photo,proc):
    import torch
    spec=plan()
    x=tensor(photo,proc,spec["full1024"])
    if worker.support(x)!=(43,43):
        raise ValueError("Verify frame padding")
    white=torch.full((3,1024,768),255,dtype=torch.uint8)
    peak=proc(white,return_tensors="pt")["pixel_values"][0,:,0,0]
    low=x[0,:,0,0]
    span=peak-low
    rgb=((x[0,:,:,43:725].permute(1,2,0)-low)/span).numpy()
    if not (span>0).all() or rgb.min()<-.001 or rgb.max()>1.001:
        raise ValueError("Unexpected normalization")
    cache={"base":x,"flip":tensor(photo,proc,spec["full1024flip"])}
    for variant in ("tint","hard","fade"):
        delta=torch.from_numpy(probe(rgb,variant)-rgb)*span
        val=x.clone()
        val[0,:,:,43:725]+=delta.permute(2,0,1)
        cache[variant]=val
    return cache


def region_input(photo,proc,row):
    from PIL import Image
    crop=photo.crop(row["box"])
    d=row["factor"]
    if d not in DIVISORS or crop.width%d or crop.height%d:
        raise ValueError("Check resolution control")
    if d>1:
        # Sampling ablation only. The box and pixel centres stay fixed.
        tiny=crop.resize((crop.width//d,crop.height//d),Image.Resampling.LANCZOS)
        crop=tiny.resize(crop.size,Image.Resampling.BICUBIC)
    if row["variant"]=="mirror":
        crop=crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return proc(crop,return_tensors="pt")["pixel_values"]


def versions():
    return {f:digest(HERE/f) for f in FILES}


def install():
    from h3_setup import extension
    worker.configs()
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(extension,k) for k in worker.HUMAN]
        sp.run([sys.executable,"-m","pip","install","--no-cache-dir","-q",
                "transformers==5.27.1","torch==2.16.0","torchvision==0.29.2",
                "safetensors==0.8.0","scipy==1.18.1","pillow==13.0.0",
                "opencv-python-headless==5.1.0.95","requests"],check=True)
        for job in jobs:
            job.result()
    with open("versions.txt","w") as out:
        sp.run([sys.executable,"-m","pip","list","--format=freeze"],stdout=out,check=True)
    import torch
    from transformers import AutoImageProcessor, AutoModelForNormalEstimation, AutoModelForPointmapEstimation
    if not torch.cuda.is_available():
        raise RuntimeError("Check GPU")
    print("READY",flush=True)


def run():
    from PIL import Image
    import numpy as np
    import torch
    import torch.nn.functional as F
    from h3_front_clean import load_human
    if (digest(Path("image.png"))!=PHOTO or os.getenv("HF_HUB_OFFLINE")!="1" or
            not torch.cuda.is_available()):
        raise ValueError("Check approved exposure, offline mode and accelerator")
    folder=Path("returns")
    folder.mkdir()
    with Image.open("image.png") as original:
        img=original.convert("RGB")
    if img.size!=SIZE:
        raise ValueError("Changed dimensions")
    torch.manual_seed(12345)
    torch.backends.cuda.matmul.fp32_precision="ieee"
    torch.backends.cudnn.conv.fp32_precision="ieee"
    (folder/"versions.txt").write_bytes(Path("versions.txt").read_bytes())
    rec=dict(jobs=planned(),items={},versions=versions(),source=PHOTO,
             torch=torch.__version__,gpu=torch.cuda.get_device_name())
    for task in ("normal","pointmap"):
        proc,model=load_human(task+"5")
        frames=frame_inputs(img,proc)
        for key,row in rec["jobs"].items():
            if row["task"]!=task:
                continue
            start=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            dx,dy=row["shift"]
            window=row["part"]!="frame"
            if window:
                x=region_input(img,proc,row)
                if dx:
                    x=F.pad(x[:,:,:,:-dx],(dx,0,0,0),mode="replicate")
            else:
                x=worker.move(frames[row["variant"]],(dx,dy))
            if x.dtype!=torch.float32 or list(x.shape)!=[1,3,1024,768]:
                raise ValueError("Check model grid")
            with torch.inference_mode():
                out=model(pixel_values=x.to("cuda"))
                scale=None
                if task=="pointmap":
                    scale=float(out.scales.item())
                    a=out.pointmaps[0,2] if window else out.pointmaps[0].permute(1,2,0)
                else:
                    # Preserve the decoder value for the whole-frame repeat.
                    a=F.normalize(out.normals,dim=1,eps=1.e-8) if window else out.normals
                    a=a[0].permute(1,2,0)
                if a.dtype!=torch.float32 or not torch.isfinite(a).all():
                    raise ValueError("Invalid prediction")
                data=a.cpu().contiguous().numpy()
                del a,out
            path=folder/(key+".npy")
            np.save(path,data,allow_pickle=False)
            rec["items"][key]=dict(input=worker.fingerprint(x),scale=scale,shape=list(data.shape),
                    sha256=digest(path),seconds=round(time.monotonic()-start,3),
                    peakMiB=int(torch.cuda.max_memory_allocated()/2**20))
            write(folder/"report.json",rec)
            print("Saved",key,rec["items"][key]["seconds"],flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print("FINISHED",flush=True)


def check(folder):
    import numpy as np
    report=json.loads((folder/"report.json").read_bytes())
    if (report["versions"]!=versions() or report["source"]!=PHOTO
            or report["jobs"]!=planned() or set(report["items"])!=set(planned())):
        raise ValueError("Mismatched study plan")
    inputs={}
    for key,row in report["jobs"].items():
        item=report["items"][key]
        path=folder/(key+".npy")
        a=np.load(path,mmap_mode="r",allow_pickle=False)
        z=row["task"]=="pointmap"
        shape=[1024,768]+([] if z and row["part"]!="frame" else [3])
        if (item["shape"]!=shape or list(a.shape)!=shape or a.dtype!=np.float32
                or digest(path)!=item["sha256"] or not np.isfinite(a).all()
                or (z and not 0<item["scale"]<1000) or (not z and item["scale"] is not None)):
            raise ValueError("Invalid return "+key)
        identity=(row["part"],row["variant"],*row["shift"])
        if inputs.setdefault(identity,item["input"])!=item["input"]:
            raise ValueError("Inputs differ by task")
    if len(set(inputs.values()))!=len(inputs):
        raise ValueError("Duplicate input")
    return report


def remote(action,root,endpoint):
    from h3_pod import transport
    if root!=FOLDER:
        raise ValueError("Use the response worker")
    ssh,scp,host=transport(endpoint,root)
    base="/root/response"
    def call(command):
        sp.run([*ssh,"cd "+base+" && "+command],check=True)
    if action=="setup":
        worker.configs()
        sp.run([*ssh,"nvidia-smi --query-gpu=name,memory.total --format=csv && mkdir -p "+base],check=True)
        call("test ! -f setup.log && test ! -f image.png")
        sp.run([*scp,*[HERE/f for f in FILES],host+":"+base+"/"],check=True)
        call("test ! -f setup.log && python -m venv --system-site-packages --without-pip env && "
             "(nohup env/bin/python -u h3_front_response.py install >setup.log 2>&1 </dev/null &)")
    elif action=="logs":
        call("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; "
             "du -sh weights/* returns 2>/dev/null; tail -c 640 setup.log; "
             "if test -f run.log; then tail -c 900 run.log; fi")
    elif action=="geometry":
        verify_boxes()
        call("grep -qx READY setup.log && test ! -f run.log && test ! -d returns")
        call(" && ".join(f'test "$(sha256sum {k} | cut -c1-64)" = {v}' for k,v in versions().items()))
        sp.run([*scp,SOURCE,host+":"+base+"/image.png"],check=True)
        call("test ! -f run.log && (nohup env HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 "
             "env/bin/python -u h3_front_response.py run >run.log 2>&1 </dev/null &)")
    elif action=="maps":
        call("grep -qx FINISHED run.log")
        if (root/"returns").exists():
            raise FileExistsError("Use the verified measurements")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            sp.run([*scp,"-r",host+":"+base+"/returns",tmp],check=True)
            folder=Path(tmp)/"returns"
            report=check(folder)
            folder.rename(root/"returns")
            print("Verified",len(report["items"]),"fields.")
    else:
        raise ValueError("Invalid action")


if __name__=="__main__":
    if sys.argv[1:]==["--plan"]:
        worker.configs()
        verify_boxes()
        print(len(planned()),"predictions. No retries. One covered front.",PHOTO)
    elif sys.argv[1:]==["--check"]:
        data=check(FOLDER/"returns")
        print(len(data["items"]),"verified")
    elif HERE==Path("/root/response") and sys.argv[1:]==["install"]:
        install()
    elif HERE==Path("/root/response") and sys.argv[1:]==["run"]:
        run()
    else:
        raise SystemExit("Local inspection only. Choose --plan or --check.")
