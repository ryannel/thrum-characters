"""Close the two-pixel blind spot in the same-photo depth comparison."""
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
import h3_native_padding as restore

SCRIPT="h3_native_phases.py"


def planned():
    """Only add the two missing horizontal phases, for the frame and its flip."""
    source=worker.planned()
    work={}
    for k,spec in source.items():
        if (spec["task"]=="pointmap" and spec["group"]=="hf"
                and spec["height"] in (1536,2048) and spec["shift"]==[0,0]):
            if not k.endswith("00"):
                raise ValueError("Check original plan")
            for dx in (1,3):
                work[k[:-2]+str(dx)+"0"]=dict(spec,shift=[dx,0])
    if len(work)!=8 or set(work)&set(source):
        raise ValueError("Expected new positions")
    return work


def versions():
    return dict(worker.versions(),**{k:digest(HERE/k) for k in (SCRIPT,restore.SCRIPT)})


def run():
    import numpy as np
    import torch
    if (digest(Path("image.png"))!=worker.PHOTO or os.getenv("HF_HUB_OFFLINE")!="1" or
            not torch.cuda.is_available()):
        raise ValueError("Check accelerator and approved front")
    folder=Path("phases")
    folder.mkdir()
    torch.manual_seed(12345)
    torch.backends.cuda.matmul.fp32_precision="ieee"
    torch.backends.cudnn.conv.fp32_precision="ieee"
    record=dict(source=worker.PHOTO,versions=versions(),jobs=planned(),items={})
    for h in (1536,2048):
        load=worker.build_hf("pointmap","5b") if h==1536 else None
        for key,row in record["jobs"].items():
            if row["height"]!=h:
                continue
            start=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            print("Starting",key,flush=True)
            if load is None:
                array,info=restore.smaller(row)
            else:
                with torch.inference_mode():
                    a,info=worker.human_output(load,row)
                    array=a.cpu().numpy()
                    del a
            if (not np.isfinite(array).all() or info["output"]!="torch.float32"
                    or array.shape!=(h,h*3//4,3)):
                raise ValueError("Invalid decoder output")
            path=folder/(key+".npy")
            np.save(path,array,allow_pickle=False)
            record["items"][key]=dict(info,shape=list(array.shape),sha256=digest(path),
                    seconds=round(time.monotonic()-start,3),peakMiB=int(torch.cuda.max_memory_allocated()/2**20))
            write(folder/"report.json",record)
            print("Saved",key,record["items"][key]["seconds"],flush=True)
            del array
            gc.collect()
        del load
        gc.collect()
        torch.cuda.empty_cache()
    print("FINISHED",flush=True)


def check(folder,prior):
    import numpy as np
    report=json.loads((folder/"report.json").read_bytes())
    if (report["versions"]!=versions() or report["source"]!=worker.PHOTO
            or report["jobs"]!=planned() or set(report["items"])!=set(planned())):
        raise ValueError("Check phase jobs")
    inputs=set(v["input"] for k,v in prior["items"].items() if "pointmap" in k)
    for k,spec in report["jobs"].items():
        item=report["items"][k]
        original=prior["items"][k[:-2]+"00"]
        path=folder/(k+".npy")
        a=np.load(path,mmap_mode="r",allow_pickle=False)
        h=spec["height"]
        shape=[h,3*h//4,3]
        if (item["shape"]!=shape or list(a.shape)!=shape or a.dtype!=np.float32
                or item["output"]!="torch.float32" or item["pad"]!=original["pad"]
                or item["input"] in inputs or digest(path)!=item["sha256"] or not np.isfinite(a).all()):
            raise ValueError("Bad position "+k)
        inputs.add(item["input"])
    return report


def remote(action,root,endpoint):
    from h3_pod import transport
    if root!=worker.FOLDER:
        raise ValueError("Use the registered receiver")
    ssh,scp,host=transport(endpoint,root)
    base="/root/native"
    def call(command):
        sp.run([*ssh,"cd "+base+" && "+command],check=True)
    if action=="relative":
        planned()
        call("test ! -f phases.log && test ! -d phases && grep -qx FINISHED windows.log")
        sp.run([*scp,HERE/SCRIPT,host+":"+base+"/"],check=True)
        cmd=" && ".join(f'test "$(sha256sum {k} | cut -d\' \' -f1)" = {v}' for k,v in versions().items())
        call(cmd)
        call("test ! -f phases.log && (nohup env HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 "
             "env/bin/python -u h3_native_phases.py run >phases.log 2>&1 </dev/null &)")
    elif action=="rangelog":
        call("grep -E '^(Starting|Saved|FINISHED)' phases.log | tail -10; tail -c 310 phases.log")
    elif action=="ranges":
        from h3_native_audit import receipt
        call("grep -qx FINISHED phases.log")
        if (root/"phases").exists():
            raise FileExistsError("Use the verified return")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            sp.run([*scp,"-r",host+":"+base+"/phases",tmp],check=True)
            folder=Path(tmp)/"phases"
            report=check(folder,receipt())
            folder.rename(root/"phases")
            print("Verified",len(report["items"]),"arrays")
    else:
        raise ValueError("Unknown phase step")


if __name__=="__main__":
    if sys.argv[1:]==["--plan"]:
        print(len(planned()),"depth predictions. No retries.")
    elif sys.argv[1:]==["--check"]:
        from h3_native_audit import receipt
        data=check(worker.FOLDER/"phases",receipt())
        print(len(data["items"]),"verified")
    elif HERE==Path("/root/native") and sys.argv[1:]==["run"]:
        run()
    else:
        raise SystemExit("Local inspection only. Choose --plan or --check.")
