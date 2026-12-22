"""One explicitly scheduled correction for decoder and scale-head limits.

Drop encoder storage after forward, before the decoder takes the very same
feature tensor. Keep all arithmetic in float32. Never retry a successful task.
The point model's final linear scale layer accepts only the 1024 grid.
Request its canonical pointmap without a metric conversion on larger grids.
"""
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

from h3_front_sensor import (
    FOLDER, PHOTO, HERE, digest, expected, plan, predict, verify, versions, write,
)


def schedule(record):
    failed=record["failed"]
    keys=[key for key, _ in expected() if key in failed]
    def eligible(k):
        memory = ("_full4096" in k or k.startswith("pointmap_full3072")) and "CUDA out of memory" in failed[k]
        shape = (k.startswith("pointmap_full") and "1024" not in k and
                 "shapes cannot be multiplied" in failed[k] and "6144x512" in failed[k])
        return (memory or shape) and k not in record["items"]
    if not keys or len(keys)!=len(failed) or not all(eligible(k) for k in keys):
        raise ValueError("Review failed tasks before attempting a memory correction")
    return keys


def stream(head, feature):
    """Same full-resolution head, with the largest intermediate split by channel.

    At 4096 x 3072 x 768 x float32 even one final feature map takes 36 GiB.
    Pixel shuffle, per-channel instance norm and the activation are separable.
    Sum the following convolution's contributions before its own instance norm.
    Every spatial strip includes its kernel halo. There is no spatial division
    during normalization. Verify floating point summation against stock at 1K.
    """
    import torch
    from torch.nn import functional as F
    first,second,third,last=head.upsample_layers
    combine,*tail=head.conv_layers
    for layer in (third,last,combine):
        conv=layer.convolution
        if (conv.groups!=1 or conv.kernel_size!=(3,3) or conv.padding!=(1,1) or
                conv.stride!=(1,1) or conv.dilation!=(1,1) or
                not isinstance(layer.norm,torch.nn.InstanceNorm2d) or
                layer.norm.affine or layer.norm.track_running_stats):
            raise ValueError("Check channel or spatial dependencies")

    def up(layer,x,i,j):
        conv=layer.convolution
        weight=conv.weight[4*i:4*j]
        bias=None if conv.bias is None else conv.bias[4*i:4*j]
        h,w=x.shape[-2:]
        a=x.new_empty((1,j-i,2*h,2*w))
        for start in range(0,h,256):
            stop=min(h,start+256)
            lo,hi=max(0,start-1),min(h,stop+1)
            piece=F.conv2d(x[:,:,lo:hi].contiguous(),weight,bias,padding=1)
            a[:,:,2*start:2*stop]=layer.pixel_shuffle(piece[:,:,start-lo:stop-lo])
            del piece
        return layer.act_fn(F.instance_norm(a,eps=layer.norm.eps))

    x=second(first(head.input_conv(feature)))
    h,w=x.shape[-2:]
    buffer=x.new_empty((1,third.convolution.out_channels//4,2*h,2*w))
    for i in range(0,buffer.shape[1],64):
        j=min(i+64,buffer.shape[1])
        buffer[:,i:j]=up(third,x,i,j)
    del x
    conv=combine.convolution
    result=buffer.new_zeros((1,conv.out_channels,4*h,4*w))
    for i in range(0,conv.in_channels,48):
        j=min(i+48,conv.in_channels)
        a=up(last,buffer,i,j)
        for start in range(0,4*h,384):
            stop=min(4*h,start+384)
            lo,hi=max(0,start-1),min(4*h,stop+1)
            add=F.conv2d(a[:,:,lo:hi].contiguous(),conv.weight[:,i:j],
                         conv.bias if i==0 else None,padding=1)
            result[:,:,start:stop].add_(add[:,:,start-lo:stop-lo])
            del add
        del a
    del buffer
    x=combine.act_fn(combine.norm(result))
    del result
    for layer in tail:
        x=layer(x)
    return head.predictor(x)


def run():
    from h3_fields import load
    from PIL import Image
    import numpy as np
    import torch

    first=verify(Path("result"),code=versions())
    keys=schedule(first)
    if digest(Path("image.png"))!=PHOTO or not torch.cuda.is_available():
        raise ValueError("Use the designated worker and original")
    folder=Path("corrected")
    folder.mkdir()
    img=Image.open("image.png").convert("RGB")
    receipt=dict(source=PHOTO, parent=digest(Path("result/measurements.json")),
                 code=digest(Path(__file__)), items={}, failed={})
    torch.manual_seed(12345)
    for k in ["pointmap_full1024",*keys]:
        task,name=k.split("_")
        start=time.monotonic()
        if task=="pointmap" and "controlError" in receipt:
            receipt["failed"][k]="Not attempted after failed streaming control"
            continue
        processor,model=load(task)
        control=k=="pointmap_full1024"
        if task=="pointmap" and not control:
            # Sapiens2ForPointmapEstimation.forward sets scales=None when this
            # optional branch is Identity. The decoder and its inputs are intact.
            model.scale_head=torch.nn.Identity()
        if task=="pointmap" and (control or plan()[name]["height"]>=3072):
            from types import MethodType
            model.decode_head.forward=MethodType(stream,model.decode_head)
        torch.cuda.reset_peak_memory_stats()
        memory=[]
        def release(module, args):
            before=torch.cuda.memory_allocated()
            model.model.to_empty(device="meta")
            torch.cuda.empty_cache()
            memory.append(int((before-torch.cuda.memory_allocated())/2**20))
            print("Released MiB",memory,flush=True)
        hook=model.decode_head.register_forward_pre_hook(release)
        try:
            with torch.inference_mode():
                out=predict(img,processor,model,task,plan()[name])
            if (list(out.shape)!=dict(expected())[k] or not np.isfinite(out).all() or
                    len(memory)!=1 or memory[0]<12000):
                raise ValueError("Unexpected decoder or output")
            if control:
                delta=np.abs(out-np.load(Path("result")/(k+".npy"),allow_pickle=False))
                receipt["control"]=dict(p99=float(np.percentile(delta,99)),peak=float(delta.max()),
                                        seconds=round(time.monotonic()-start,3))
                print("Control",receipt["control"],flush=True)
                if receipt["control"]["p99"]>.00005 or receipt["control"]["peak"]>.001:
                    raise ValueError("Streaming check failed")
                continue
            path=folder/(k+".npy")
            np.save(path,out.astype("<f4"),allow_pickle=False)
            receipt["items"][k]=dict(seconds=round(time.monotonic()-start,3),releasedMiB=memory[0],
                                    units="canonical" if task=="pointmap" else "direction",
                                    shape=list(out.shape),sha256=digest(path),
                                    peakMiB=int(torch.cuda.max_memory_allocated()/2**20))
            print(k,receipt["items"][k],flush=True)
        except (RuntimeError, ValueError) as err:
            print("Failed",k,str(err)[:300],flush=True)
            if control:
                receipt.pop("control",None)
                receipt["controlError"]=str(err)[:300]
            else:
                receipt["failed"][k]=str(err)[:300]
        finally:
            hook.remove()
            del model,processor
            torch.cuda.empty_cache()
        write(folder/"measurements.json",receipt)
    write(folder/"measurements.json",receipt)
    print("FINISHED",flush=True)


def check(folder,original):
    import numpy as np
    first=verify(original)
    keys=set(schedule(first))
    rec=json.loads((folder/"measurements.json").read_bytes())
    if (rec["source"]!=PHOTO or rec["parent"]!=digest(original/"measurements.json")
            or rec["code"]!=digest(Path(__file__)) or set(rec["items"])&set(rec["failed"])
            or set(rec["items"])|set(rec["failed"])!=keys):
        raise ValueError("Different capture, code or attempts")
    if any(k.startswith("pointmap") for k in rec["items"]):
        if not (0<=rec["control"]["p99"]<=.00005 and 0<=rec["control"]["peak"]<=.001):
            raise ValueError("Unverified streaming arithmetic")
    for k,b in rec["items"].items():
        path=folder/(k+".npy")
        a=np.load(path,allow_pickle=False,mmap_mode="r")
        if (b["shape"]!=dict(expected())[k] or list(a.shape)!=b["shape"] or
                a.dtype!=np.float32 or not np.isfinite(a).all() or digest(path)!=b["sha256"]
                or b["units"]!=("canonical" if k.startswith("pointmap_") else "direction")
                or b["releasedMiB"]<12000):
            raise ValueError("Unverified correction "+k)
    return rec


def remote(action,root,endpoint):
    from h3_pod import transport
    if root!=FOLDER:
        raise ValueError("Use the separate front receipt folder")
    ssh,scp,host=transport(endpoint,root)
    base="/root/front"
    def call(command):
        sp.run([*ssh,"cd "+base+" && "+command],check=True)
    if action=="correct4k":
        call("grep -qx FINISHED run.log && test ! -f correct.log")
        sp.run([*scp,HERE/"h3_front_memory.py",host+":"+base+"/"],check=True)
        call("test ! -f correct.log && (nohup env HF_HUB_OFFLINE=1 env/bin/python -u "
             "h3_front_memory.py run >correct.log 2>&1 </dev/null &)")
    elif action=="progress":
        call("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; "
             "ps -C python -o etimes,%cpu,rss,state; "
             "if test -f correct.log; then tail -c 850 correct.log; else tail -c 800 run.log; fi")
    elif action=="maps4k":
        call("grep -qx FINISHED correct.log")
        if (root/"corrected").exists():
            raise FileExistsError("Use the saved result")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            sp.run([*scp,"-r",host+":"+base+"/corrected",tmp],check=True)
            folder=Path(tmp)/"corrected"
            report=check(folder,root/"result")
            folder.rename(root/"corrected")
            print("Verified",len(report["items"]),"arrays",report["failed"])


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        data=check(FOLDER/"corrected",FOLDER/"result")
        print(len(data["items"]),"verified. Failures",data["failed"])
    elif sys.argv[1:]==["run"] and HERE==Path("/root/front"):
        run()
    else:
        raise SystemExit("Local inspection only. Choose --check.")
