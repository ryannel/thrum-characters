"""Missing odd sampling positions on the registered normal windows."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

from h3 import digest, write, HERE
import h3_native_windows as windows

SCRIPT="h3_window_phases.py"
worker=windows.worker


def planned():
    return {k+str(dx):dict(row,shift=dx) for k,row in windows.planned().items()
            if row["task"]=="pointmap" and row["shift"]==0 for dx in (1,3)}


def versions():
    return dict(windows.versions(),**{SCRIPT:digest(HERE/SCRIPT)})


def run():
    from PIL import Image
    import numpy as np
    import torch
    import torch.nn.functional as F
    from h3_front_clean import load_human
    if (digest(Path("image.png"))!=worker.PHOTO or os.getenv("HF_HUB_OFFLINE")!="1" or
            not torch.cuda.is_available()):
        raise ValueError("Check accelerator and approved front")
    folder=Path("odd")
    folder.mkdir()
    with Image.open("image.png") as original:
        img=original.convert("RGB")
    if img.size!=windows.SIZE:
        raise ValueError("Changed source")
    torch.manual_seed(12345)
    torch.backends.cuda.matmul.fp32_precision="ieee"
    torch.backends.cudnn.conv.fp32_precision="ieee"
    record=dict(source=worker.PHOTO,versions=versions(),jobs=planned(),items={})
    prior=json.loads(Path("windows/report.json").read_bytes())
    if prior["jobs"]!=windows.planned() or prior["versions"]!=windows.versions():
        raise ValueError("Changed windows")
    proc,model=load_human("pointmap5")
    for key,row in record["jobs"].items():
        start=time.monotonic()
        dx=row["shift"]
        crop=img.crop(row["box"])
        x=proc(crop,return_tensors="pt")["pixel_values"]
        parent=prior["items"][key[:-1]]["input"]
        if worker.fingerprint(x)!=parent:
            raise ValueError("Check prior input")
        x=F.pad(x[:,:,:,:-dx],(dx,0,0,0),mode="replicate")
        with torch.inference_mode():
            out=model(pixel_values=x.to("cuda"))
            a=out.pointmaps[0,2].cpu().contiguous().numpy()
            del out
        if a.shape!=(1024,768) or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError("Changed decoder output")
        path=folder/(key+".npy")
        np.save(path,a,allow_pickle=False)
        record["items"][key]=dict(shape=list(a.shape),sha256=digest(path),
                parent=parent,input=worker.fingerprint(x),seconds=round(time.monotonic()-start,3))
        write(folder/"report.json",record)
        print("Saved",key,record["items"][key]["seconds"],flush=True)
    print("FINISHED",flush=True)


def check(folder,prior):
    import numpy as np
    data=json.loads((folder/"report.json").read_bytes())
    if (data["versions"]!=versions() or data["source"]!=worker.PHOTO or
            data["jobs"]!=planned() or set(data["items"])!=set(planned())):
        raise ValueError("Incompatible phase receipt")
    seen=set(row["input"] for row in prior["items"].values())
    for k,item in data["items"].items():
        path=folder/(k+".npy")
        a=np.load(path,mmap_mode="r",allow_pickle=False)
        if (item["parent"]!=prior["items"][k[:-1]]["input"] or item["input"] in seen or
                item["shape"]!=[1024,768] or a.shape!=(1024,768) or a.dtype!=np.float32
                or digest(path)!=item["sha256"] or not np.isfinite(a).all()):
            raise ValueError("Missing or repeated window")
        seen.add(item["input"])
    return data


def remote(action,root,endpoint):
    from h3_pod import transport
    if root!=worker.FOLDER:
        raise ValueError("Use the registered receiver")
    ssh,scp,host=transport(endpoint,root)
    base="/root/native"
    def call(command):
        sp.run([*ssh,"cd "+base+" && "+command],check=True)
    if action=="probe":
        windows.check(root/"windows")
        call("test ! -f odd.log && test ! -d odd && grep -qx FINISHED phases.log")
        sp.run([*scp,HERE/SCRIPT,host+":"+base+"/"],check=True)
        cmd=" && ".join(f'test "$(sha256sum {k} | cut -d\' \' -f1)" = {v}' for k,v in versions().items())
        call(cmd)
        call("test ! -f odd.log && (nohup env HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 "
             "env/bin/python -u h3_window_phases.py run >odd.log 2>&1 </dev/null &)")
    elif action=="inspect":
        call("tail -c 520 odd.log")
    elif action=="controls":
        call("grep -qx FINISHED odd.log")
        if (root/"odd").exists():
            raise FileExistsError("Use the verified return")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            sp.run([*scp,"-r",host+":"+base+"/odd",tmp],check=True)
            folder=Path(tmp)/"odd"
            report=check(folder,windows.check(root/"windows"))
            folder.rename(root/"odd")
            print("Verified",len(report["items"]),"arrays")
    else:
        raise ValueError("Unknown sampling offset step")


if __name__=="__main__":
    if sys.argv[1:]==["--plan"]:
        print(len(planned()),"window depths. No retries.")
    elif sys.argv[1:]==["--check"]:
        data=check(worker.FOLDER/"odd",windows.check(worker.FOLDER/"windows"))
        print(len(data["items"]),"verified")
    elif HERE==Path("/root/native") and sys.argv[1:]==["run"]:
        run()
    else:
        raise SystemExit("Local inspection only. Choose --plan or --check.")
