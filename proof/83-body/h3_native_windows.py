"""One unchanged exposure, three window controls. Numeric fields only."""
import gc
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

from h3 import digest, write, HERE
import h3_front_native as worker

SCRIPT="h3_native_windows.py"
SIZE=(5632,8448)
# Saved in fields.json and tiles.json. Verify these against the pinned
# records when dispatching, without transferring any additional photo.
BOXES={
    "head":(2062,0,3598,2048),
    "hand0":(305,3688,1457,5224),
    "hand1":(4175,3679,5327,5215),
    "foot0":(2473,6400,4009,8448),
    "foot1":(1621,6400,3157,8448),
}


def expand(box):
    """Same pixel centres, 25% more context, translate at image borders."""
    a,b,c,d=box
    w,h=(c-a)*5//4,(d-b)*5//4
    x=min(SIZE[0]-w,max(0,(a+c-w)//2))
    y=min(SIZE[1]-h,max(0,(b+d-h)//2))
    result=[x,y,x+w,y+h]
    if not (x<=a<c<=x+w and y<=b<d<=y+h and 4*w==3*h):
        raise ValueError("Check bounds")
    return result


def planned():
    tasks={}
    for name,box in BOXES.items():
        for role,task,h,shift,flip in [
                ("base","normal",1024,0,False),("mirror","normal",1024,0,True),
                ("context","normal",1024,0,False),("large","normal",1536,0,False),
                ("reverse","normal",1536,0,True),("z","pointmap",1024,0,False),
                ("z2","pointmap",1024,2,False),("contextz","pointmap",1024,0,False),
                ("contextz2","pointmap",1024,2,False)]:
            region=expand(box) if role.startswith("context") else list(box)
            tasks[name+"_"+role]=dict(box=region,task=task,height=h,shift=shift,flip=flip)
    return tasks


def verify_boxes():
    from h3_front_observe import source_windows
    records={k:tuple(box) for k,box,*_ in source_windows() if k in BOXES}
    if records!=BOXES or digest(worker.SOURCE)!=worker.PHOTO:
        raise ValueError("Restore the original registered windows")


def versions():
    return dict(worker.versions(),**{SCRIPT:digest(HERE/SCRIPT)})


def run():
    from PIL import Image
    import numpy as np
    import torch
    import torch.nn.functional as F
    from h3_front_clean import load_human
    if (digest(Path("image.png"))!=worker.PHOTO or os.getenv("HF_HUB_OFFLINE")!="1" or
            not torch.cuda.is_available()):
        raise ValueError("Check accelerator and approved front")
    folder=Path("windows")
    folder.mkdir()
    with Image.open("image.png") as original:
        img=original.convert("RGB")
    if img.size!=SIZE:
        raise ValueError("Changed source")
    torch.manual_seed(12345)
    torch.backends.cuda.matmul.fp32_precision="ieee"
    torch.backends.cudnn.conv.fp32_precision="ieee"
    record=dict(source=worker.PHOTO,versions=versions(),jobs=planned(),items={})
    for task in ("normal","pointmap"):
        proc,model=load_human(task+"5")
        for key,row in record["jobs"].items():
            if row["task"]!=task:
                continue
            start=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            h=row["height"]
            w=h*3//4
            proc.size=dict(height=h,width=w)
            crop=img.crop(row["box"])
            if row["flip"]:
                crop=crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            x=proc(crop,return_tensors="pt")["pixel_values"]
            if list(x.shape)!=[1,3,h,w] or x.dtype!=torch.float32:
                raise ValueError("Wrong processor size or precision")
            if row["shift"]:
                # Full-bleed windows have no black border. Replicate exactly
                # two input columns and exclude this margin on both sides.
                x=F.pad(x[:,:,:,:-2],(2,0,0,0),mode="replicate")
            with torch.inference_mode():
                out=model(pixel_values=x.to("cuda"))
                if task=="normal":
                    a=F.normalize(out.normals,dim=1,eps=1.e-8)[0].permute(1,2,0)
                else:
                    a=out.pointmaps[0,2]
                if a.dtype!=torch.float32:
                    raise ValueError("Keep float32 through export")
                array=a.cpu().contiguous().numpy()
                del a,out
            if not np.isfinite(array).all():
                raise ValueError("Bad sample")
            path=folder/(key+".npy")
            np.save(path,array,allow_pickle=False)
            record["items"][key]=dict(shape=list(array.shape),sha256=digest(path),
                    input=worker.fingerprint(x),seconds=round(time.monotonic()-start,3),
                    peakMiB=int(torch.cuda.max_memory_allocated()/2**20))
            write(folder/"report.json",record)
            print("Saved",key,record["items"][key]["seconds"],flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print("FINISHED",flush=True)

def check(folder):
    import numpy as np
    report=json.loads((folder/"report.json").read_bytes())
    if (report["versions"]!=versions() or report["source"]!=worker.PHOTO
            or report["jobs"]!=planned() or set(report["items"])!=set(planned())):
        raise ValueError("Check window jobs")
    for key,row in report["jobs"].items():
        item=report["items"][key]
        path=folder/(key+".npy")
        a=np.load(path,mmap_mode="r",allow_pickle=False)
        h=row["height"]
        shape=[h,3*h//4]+([3] if row["task"]=="normal" else [])
        if (item["shape"]!=shape or list(a.shape)!=shape or a.dtype!=np.float32
                or digest(path)!=item["sha256"] or not np.isfinite(a).all()):
            raise ValueError("Bad window "+key)
    for name in BOXES:
        ids={k:j["input"] for k,j in report["items"].items() if k.startswith(name+"_")}
        if (ids[name+"_base"]!=ids[name+"_z"] or ids[name+"_context"]!=ids[name+"_contextz"]
                or len(set(ids.values()))!=7):
            raise ValueError("Mismatched model inputs")
    return report


def remote(action,root,endpoint):
    from h3_pod import transport
    if root!=worker.FOLDER:
        raise ValueError("Use the registered receiver")
    ssh,scp,host=transport(endpoint,root)
    base="/root/native"
    def call(command):
        sp.run([*ssh,"cd "+base+" && "+command],check=True)
    if action=="regions":
        verify_boxes()
        call("test ! -f windows.log && test ! -d windows && grep -qx FINISHED padding.log")
        sp.run([*scp,HERE/SCRIPT,host+":"+base+"/"],check=True)
        cmd=" && ".join(f'test "$(sha256sum {k} | cut -d\' \' -f1)" = {v}' for k,v in versions().items())
        call(cmd)
        call("test ! -f windows.log && (nohup env HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 "
             "env/bin/python -u h3_native_windows.py run >windows.log 2>&1 </dev/null &)")
    elif action=="probelog":
        call("tail -c 640 windows.log")
    elif action=="tiles":
        call("grep -qx FINISHED windows.log")
        if (root/"windows").exists():
            raise FileExistsError("Use the verified return")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            sp.run([*scp,"-r",host+":"+base+"/windows",tmp],check=True)
            folder=Path(tmp)/"windows"
            report=check(folder)
            folder.rename(root/"windows")
            print("Verified",len(report["items"]),"arrays")
    else:
        raise ValueError("Unknown window step")


if __name__=="__main__":
    if sys.argv[1:]==["--plan"]:
        verify_boxes()
        print(len(planned()),"predictions. No retries.",len(BOXES),"windows")
    elif sys.argv[1:]==["--check"]:
        verify_boxes()
        data=check(worker.FOLDER/"windows")
        print(len(data["items"]),"verified")
    elif HERE==Path("/root/native") and sys.argv[1:]==["run"]:
        run()
    else:
        raise SystemExit("Local inspection only. Choose --plan or --check.")
