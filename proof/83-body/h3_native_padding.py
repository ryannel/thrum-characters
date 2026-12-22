"""Complete jobs blocked by missing official metadata or decoder memory."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time
from unittest.mock import patch

import h3_front_native as worker
from h3 import digest, write, HERE

SCRIPT="h3_native_padding.py"
KEYS=("meta_normal_0","meta_normal_2","hf_normal_official")


def missing(parent):
    versions=worker.versions()
    for k in KEYS:
        r=parent[worker.planned()[k]["group"]]
        message=r["failed"].get(k,"")
        if (k in r["items"] or r["versions"]!=versions or r["source"]!=worker.PHOTO
                or r["jobs"][k]!=worker.planned()[k]):
            raise ValueError("Check prior return")
        if (k.startswith("meta") and message!="load: 'padding_size'" or
                k.startswith("hf") and "pixels_normal.npy" not in message):
            raise ValueError("Not a missing pad record")
    return KEYS


def memory(parent):
    """Include one matched control before using a lower memory path."""
    data=parent["hf"]
    tasks={}
    for k,msg in sorted(data["failed"].items()):
        if "out of memory" not in msg.lower():
            continue
        spec=worker.planned()[k]
        if (k in data["items"] or data["jobs"][k]!=spec or spec["height"]!=2048
                or spec["group"]!="hf"):
            raise ValueError("Check memory error")
        tasks.setdefault(spec["task"],[]).append(k)
    probes={}
    for task,jobs in tasks.items():
        good=next((k for k in sorted(data["items"]) if k.startswith(f"hf_{task}_2048_")),None)
        if not good:
            raise ValueError("Need a 2K reference to check decoder arithmetic")
        probes["control_"+good]=good
        probes.update({k:k for k in jobs})
    return probes


def smaller(spec):
    import torch
    from PIL import Image
    from h3_front_clean import load_human
    task=spec["task"]
    proc,model=load_human(task+"5")
    if task=="pointmap":
        model.scale_head=torch.nn.Identity()
    def release(module,args):
        model.model.to_empty(device="meta")
        torch.cuda.empty_cache()
    hook=model.decode_head.register_forward_pre_hook(release)
    def infer(row):
        img=Image.open("image.png").convert("RGB")
        view=worker.plan()["full2048"+("flip" if row["flip"] else "")]
        x=worker.move(worker.tensor(img,proc,view),row["shift"]).to("cuda")
        out=model(pixel_values=x)
        return (out.normals if task=="normal" else out.pointmaps),None,x
    try:
        with torch.inference_mode():
            result,info=worker.human_output(infer,spec)
    finally:
        hook.remove()
    return result.cpu().numpy(),info


def parents(root):
    return {k:json.loads((root/k/"report.json").read_bytes()) for k in ("meta","hf")}


def keep_padding():
    """Only retain the pad tuple already calculated by NormalResizePadImage."""
    initialize=worker.upstream()
    def load(*args,**kwargs):
        model=initialize(*args,**kwargs)
        last=model.pipeline.transforms[-1]
        if type(last).__name__!="NormalPackInputs" or "padding_size" in last.meta_keys:
            raise ValueError("Check Meta pipeline")
        last.meta_keys=(*last.meta_keys,"padding_size")
        return model
    with patch.object(worker,"upstream",return_value=load):
        return worker.build_meta("normal","5b")


def run():
    import gc
    import torch
    import numpy as np
    previous=parents(Path("returns"))
    keys=missing(previous)
    low=memory(previous)
    if digest(Path("image.png"))!=worker.PHOTO or os.getenv("HF_HUB_OFFLINE")!="1":
        raise ValueError("Check source")
    folder=Path("padding")
    folder.mkdir()
    rec=dict(items={},code=digest(HERE/SCRIPT),versions=worker.versions(),source=worker.PHOTO)
    torch.manual_seed(12345)
    torch.backends.cuda.matmul.fp32_precision="ieee"
    torch.backends.cudnn.conv.fp32_precision="ieee"
    for group in ("meta","hf"):
        print("Loading",group,flush=True)
        load=keep_padding() if group=="meta" else worker.build_hf("normal","5b")
        for key in keys:
            spec=worker.planned()[key]
            if spec["group"]!=group:
                continue
            start=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                out,attr=worker.human_output(load,spec)
            path=folder/(key+".npy")
            np.save(path,out.cpu().numpy(),allow_pickle=False)
            rec["items"][key]=dict(attr,shape=list(out.shape),sha256=digest(path),
                  seconds=round(time.monotonic()-start,3),peakMiB=int(torch.cuda.max_memory_allocated()/2**20))
            write(folder/"report.json",rec)
            print("Saved",key,flush=True)
            del out
        del load
        gc.collect()
        torch.cuda.empty_cache()
    for name,key in low.items():
        print("Release encoder",name,flush=True)
        spec=worker.planned()[key]
        start=time.monotonic()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        a,attr=smaller(spec)
        path=folder/(name+".npy")
        np.save(path,a,allow_pickle=False)
        rec["items"][name]=dict(attr,shape=list(a.shape),sha256=digest(path),
              seconds=round(time.monotonic()-start,3),peakMiB=int(torch.cuda.max_memory_allocated()/2**20))
        write(folder/"report.json",rec)
        if name.startswith("control_"):
            compare(a,np.load(Path("returns/hf")/(key+".npy"),allow_pickle=False))
        print("Saved",name,flush=True)
        del a
        gc.collect()
    print("FINISHED",flush=True)


def compare(a,b):
    import numpy as np
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid memory control")
    delta=np.abs(a-b)
    print("Control error",np.percentile(delta,[50,99,100]),flush=True)
    if delta.max()>1.e-5:
        raise ValueError("Unexpected decoder change")


def check(folder,original):
    import numpy as np
    rec=json.loads((folder/"report.json").read_bytes())
    previous=parents(original)
    low=memory(previous)
    if (set(rec["items"])!=set(missing(previous))|set(low) or
        rec["versions"]!=worker.versions() or rec["code"]!=digest(HERE/SCRIPT)
        or rec["source"]!=worker.PHOTO):
        raise ValueError("Different plan or code")
    for k,item in rec["items"].items():
        f=folder/(k+".npy")
        a=np.load(f,mmap_mode="r",allow_pickle=False)
        h=2048 if k in low else 1024
        left,right=item["pad"]
        if (list(a.shape)!=[h,3*h//4,3] or list(a.shape)!=item["shape"] or
            abs(left+right-h/12)>1.1 or abs(left-right)>1 or a.dtype!=np.float32 or not np.isfinite(a).all()
            or digest(f)!=item["sha256"]):
            raise ValueError("Different return")
        if k.startswith("control_"):
            source=original/"hf"/(low[k]+".npy")
            first=previous["hf"]["items"][low[k]]
            if digest(source)!=first["sha256"] or first["input"]!=item["input"]:
                raise ValueError("Different matched pair")
            compare(a,np.load(source,allow_pickle=False))
    if rec["items"][KEYS[0]]["input"]!=rec["items"][KEYS[-1]]["input"]:
        raise ValueError("Need identical input")
    return rec


def remote(action,root,endpoint):
    from h3_pod import transport
    if root!=worker.FOLDER:
        raise ValueError("Use the designated receiver")
    ssh,scp,host=transport(endpoint,root)
    base="/root/native"
    def call(command):
        sp.run([*ssh,"cd "+base+" && "+command],check=True)
    if action=="complete":
        call("test ! -f padding.log && test ! -d padding && grep -qx FINISHED run.log")
        sp.run([*scp,HERE/SCRIPT,host+":"+base+"/"],check=True)
        call("test ! -f padding.log && (nohup env HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 "
             "env/bin/python -u h3_native_padding.py run >padding.log 2>&1 </dev/null &)")
    elif action=="progress":
        call("tail -c 700 padding.log")
    elif action=="fetch":
        call("grep -qx FINISHED padding.log")
        if (root/"padding").exists():
            raise FileExistsError("Use the verified return")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            sp.run([*scp,"-r",host+":"+base+"/padding",tmp],check=True)
            folder=Path(tmp)/"padding"
            report=check(folder,root/"returns")
            folder.rename(root/"padding")
            print("Verified",len(report["items"]),"arrays")
    else:
        raise ValueError("Unknown metadata recovery step")


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        data=check(worker.FOLDER/"padding",worker.FOLDER/"returns")
        print(sorted(data["items"]))
    elif HERE==Path("/root/native") and sys.argv[1:]==["run"]:
        run()
    else:
        raise SystemExit("Local inspection only. Choose --check.")
