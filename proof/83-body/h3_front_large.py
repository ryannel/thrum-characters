"""Measure the remaining relative ranges, preserving full-channel convolution.

The original channel-wise summation missed the full-frame numerical control.
Store the large activation on the disposable worker and process each complete
channel set with a one-pixel halo. No images or weights are returned.
"""
from pathlib import Path
import json
import subprocess as sp
import sys
import tempfile
import time

from h3_front_sensor import (
    PHOTO,HERE,FOLDER,digest,predict,write,expected,plan,
)
import h3_front_memory as memory


def available():
    import shutil
    return shutil.disk_usage(".").free/2**30


def streamed(head, x):
    import torch
    import numpy as np
    from torch.nn import functional as F
    first,second,third,last=head.upsample_layers
    combine,*tail=head.conv_layers
    if (last.convolution.kernel_size!=(3,3) or last.convolution.padding!=(1,1)
            or last.convolution.stride!=(1,1) or last.convolution.groups!=1 or
            last.norm.affine or last.norm.track_running_stats or
            not isinstance(last.norm,torch.nn.InstanceNorm2d) or
            combine.convolution.kernel_size!=(3,3) or combine.convolution.padding!=(1,1)):
        raise ValueError("Check decoder assumptions")
    x=third(second(first(head.input_conv(x))))
    _,_,h,w=x.shape
    hc,wc=2*h,2*w
    channels=last.convolution.out_channels//4
    if available()<channels*hc*wc*4/2**30+6:
        raise ValueError("Insufficient temporary disk")
    # Keep one full NCHW activation outside GPU memory. Preserve instance norm
    # across the entire image. Only the two 3x3 convolutions may be split.
    with tempfile.TemporaryFile(dir=".") as scratch:
        raw=np.memmap(scratch,dtype=np.float32,mode="w+",shape=(1,channels,hc,wc))
        width=48
        for i in range(0,channels,width):
            j=min(i+width,channels)
            weight=last.convolution.weight[4*i:4*j]
            bias=last.convolution.bias[4*i:4*j]
            a=x.new_empty((1,j-i,hc,wc))
            for y in range(0,h,512):
                end=min(y+512,h)
                lo,hi=max(y-1,0),min(end+1,h)
                c=F.conv2d(x[:,:,lo:hi].contiguous(),weight,bias,padding=1)
                a[:,:,2*y:2*end]=last.pixel_shuffle(c[:,:,y-lo:end-lo])
                del c
            b=last.act_fn(F.instance_norm(a,eps=last.norm.eps))
            raw[:,i:j]=b.cpu().numpy()
            del a,b
        result=x.new_empty((1,combine.convolution.out_channels,hc,wc))
        del x
        for y in range(0,hc,512):
            end=min(y+512,hc)
            lo,hi=max(y-1,0),min(end+1,hc)
            block=torch.from_numpy(raw[:,:,lo:hi]).contiguous().to(result.device)
            result[:,:,y:end]=combine.convolution(block)[:,:,y-lo:end-lo]
            del block
        del raw
    x=combine.act_fn(combine.norm(result))
    del result
    for layer in tail:
        x=layer(x)
    return head.predictor(x)


def pending(prior):
    selected=[key for key, _ in expected() if key.startswith("pointmap_")
              and prior["failed"].get(key)=="Not attempted after failed streaming control"]
    if (not selected or any("1024" in k or k in prior["items"] for k in selected)
            or prior.get("controlError")!="Streaming check failed"):
        raise ValueError("No outstanding range tasks of this kind")
    return selected


def audit(data, ref):
    import numpy as np
    delta=np.abs(data-ref)
    use=(ref>1.3)&(ref<3.1)
    return dict(p99=float(np.percentile(delta,99)),peak=float(delta.max()),
                plausible99=float(np.percentile(delta[use],99)),plausiblePeak=float(delta[use].max()))


def confirmed(score):
    return 0<=score["p99"]<=.00005 and 0<=score["peak"]<=.001


def run():
    from h3_fields import load
    from PIL import Image
    from types import MethodType
    import numpy as np
    import torch

    original=Path("result")
    prior=Path("corrected")
    tasks=pending(memory.check(prior,original))
    if digest(Path("image.png"))!=PHOTO or not torch.cuda.is_available():
        raise ValueError("Check source")
    folder=Path("scale")
    folder.mkdir()
    img=Image.open("image.png").convert("RGB")
    rec=dict(source=PHOTO, parent=digest(prior/"measurements.json"), code=digest(Path(__file__)),
             items={}, failed={})
    torch.manual_seed(12345)
    for k in ["pointmap_full1024",*tasks]:
        name=k.split("_")[1]
        control=name=="full1024"
        stream=control or plan()[name]["height"]>=3072
        if not control and stream and ("control" not in rec or not confirmed(rec["control"])):
            rec["failed"][k]="Not attempted after full-channel check"
            continue
        start=time.monotonic()
        processor,model=load("pointmap")
        if not control:
            model.scale_head=torch.nn.Identity()
        if stream:
            model.decode_head.forward=MethodType(streamed,model.decode_head)
        torch.cuda.reset_peak_memory_stats()
        def release(module,args):
            model.model.to_empty(device="meta")
            torch.cuda.empty_cache()
        hook=model.decode_head.register_forward_pre_hook(release)
        try:
            with torch.inference_mode():
                out=predict(img,processor,model,"pointmap",plan()[name])
            if list(out.shape)!=dict(expected())[k] or not np.isfinite(out).all():
                raise ValueError("Invalid prediction")
            path=folder/(k+".npy")
            np.save(path,out.astype("<f4"),allow_pickle=False)
            if control:
                rec["control"]=audit(out,np.load(original/path.name,allow_pickle=False))
                print("Control",rec["control"],flush=True)
            rec["items"][k]=dict(seconds=round(time.monotonic()-start,3),stream=stream,
                 units="control" if control else "canonical",sha256=digest(path),
                 peakMiB=int(torch.cuda.max_memory_allocated()/2**20))
            print(k,rec["items"][k],flush=True)
        except (RuntimeError,ValueError,OSError) as exc:
            rec["failed"][k]=str(exc)[:240]
            print("Failed",k,rec["failed"][k],flush=True)
        finally:
            hook.remove()
            del processor,model
            torch.cuda.empty_cache()
        write(folder/"measurements.json",rec)
    write(folder/"measurements.json",rec)
    print("FINISHED",flush=True)


def check(folder, root):
    import numpy as np
    prior=memory.check(root/"corrected",root/"result")
    control="pointmap_full1024"
    required=set([control,*pending(prior)])
    rec=json.loads((folder/"measurements.json").read_bytes())
    if (rec["source"]!=PHOTO or rec["parent"]!=digest(root/"corrected/measurements.json")
            or rec["code"]!=digest(Path(__file__)) or set(rec["items"])&set(rec["failed"])
            or set(rec["items"])|set(rec["failed"])!=required):
        raise ValueError("Wrong provenance or completion")
    for k,item in rec["items"].items():
        path=folder/(k+".npy")
        x=np.load(path,allow_pickle=False,mmap_mode="r")
        streamed_here=k==control or plan()[k.split("_")[1]]["height"]>=3072
        if (list(x.shape)!=dict(expected())[k] or digest(path)!=item["sha256"]
                or x.dtype!=np.float32 or not np.isfinite(x).all()
                or item["stream"]!=streamed_here):
            raise ValueError("Wrong range data")
        if k==control:
            raw=np.load(root/"result"/path.name,allow_pickle=False)
            if rec["control"]!=audit(x,raw) or item["units"]!="control":
                raise ValueError("Changed arithmetic test")
        elif item["units"]!="canonical" or streamed_here and (
                control not in rec["items"] or not confirmed(rec["control"])):
            raise ValueError("Unsupported relative depth")
    return rec


def remote(action,root,endpoint):
    from h3_pod import transport
    if root!=FOLDER:
        raise ValueError("Use the designated return folder")
    ssh,scp,host=transport(endpoint,root)
    base="/root/front"
    def call(command):
        sp.run([*ssh,"cd "+base+" && "+command],check=True)
    if action=="relative":
        call("grep -qx FINISHED correct.log && test ! -f scale.log")
        sp.run([*scp,HERE/"h3_front_large.py",host+":"+base+"/"],check=True)
        call("test ! -f scale.log && (nohup env HF_HUB_OFFLINE=1 env/bin/python -u "
             "h3_front_large.py run >scale.log 2>&1 </dev/null &)")
    elif action=="rangelog":
        call("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; "
             "df -h .; tail -c 1024 scale.log")
    elif action=="ranges":
        call("grep -qx FINISHED scale.log")
        if (root/"scale").exists():
            raise FileExistsError("Use the saved result")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            sp.run([*scp,"-r",host+":"+base+"/scale",tmp],check=True)
            folder=Path(tmp)/"scale"
            report=check(folder,root)
            folder.rename(root/"scale")
            print("Verified",len(report["items"]),"arrays",report["failed"])


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        data=check(FOLDER/"scale",FOLDER)
        print(len(data["items"]),"verified. Failures",data["failed"])
    elif sys.argv[1:]==["run"] and HERE==Path("/root/front"):
        run()
    else:
        raise SystemExit("Local inspection only. Choose --check.")
