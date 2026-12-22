"""Run one registered, covered photograph through raw open-weight field estimators.

The controller owns the budget and the key. Setup is separate from the
offline worker. No server, geometry generator or arbitrary upload path.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

from h3 import digest, write, HERE
from h3_front_sensor import PHOTO, SOURCE, FILES, MODELS, plan, tensor

FOLDER = SOURCE.parents[2] / "front-native"
MANIFEST = "h3-native-models.json"
PIN = "43938cbed9e285c347f7a66cc651e851be9a9e9a9e77292239f51fb585ec94b3"
EXTRA = (*FILES, "h3_front_clean.py", MANIFEST, "h3_front_native.py")
GROUPS = ("meta","hf","kijai","marigold")
HUMAN = ("pointmap","normal")


def configs():
    if digest(HERE/MANIFEST)!=PIN or digest(HERE/"h3-turn-models.json")!=MODELS:
        raise ValueError("Check upstream pins")
    return json.loads((HERE/MANIFEST).read_bytes())


def versions():
    return {f:digest(HERE/f) for f in EXTRA}


def planned():
    """Each row is one named forward pass. Use separate phase, flip and sign controls."""
    jobs={}
    def add(group,key,task,h=1024,offset=(0,0),flip=False,size="5b",path="original"):
        jobs[key]=dict(group=group,task=task,height=h,shift=list(offset),flip=flip,size=size,path=path)
    for task in HUMAN:
        for i in (0,2):
            add("meta",f"meta_{task}_{i}",task,offset=(i,0),path="official")
            for size in ("0.4b","5b"):
                add("kijai",f"k{size}_{task}_{i}",task,offset=(i,0),size=size,path="kijai")
        for path in ("official","direct"):
            add("hf",f"hf_{task}_{path}",task,path=path)
        for h in (1536,2048):
            for dx,dy,flip in [(0,0,False),(2,0,False),(0,2,False),(0,0,True),(2,0,True)]:
                suffix="flip" if flip else "frame"
                add("hf",f"hf_{task}_{h}_{suffix}{dx}{dy}",task,h,(dx,dy),flip)
    for task in ("depth","normals"):
        for h in (1536,2016,2496):
            add("marigold",f"mg_{task}_{h}",task,h,size="int8",path="comfy")
            if h==2016:
                add("marigold",f"mg_{task}_{h}_flip",task,h,flip=True,size="int8",path="comfy")
    return jobs


def need(url,path,record):
    from h3_front_clean import download
    download(url,path,record["sha256"])
    if record.get("size",path.stat().st_size)!=path.stat().st_size:
        raise ValueError("Size mismatch")


def install():
    from h3_setup import extension
    lock=configs()
    # Do not execute a downloaded module until its archive matches the pin.
    for name,target in (("comfy","ComfyUI"),("meta","meta"),("kijai","kijai")):
        v=lock[name]
        dest=Path(target)
        file=Path(name+".tar.gz")
        need(f'https://codeload.github.com/{v["repo"]}/tar.gz/{v["revision"]}',file,v)
        dest.mkdir(exist_ok=True)
        sp.run(["tar","-xzf",file,"-C",dest,"--strip-components=1"],check=True)
    t=lock["templates"]
    for role in ("normals","depth"):
        name=t[role]["name"]
        need(f'https://raw.githubusercontent.com/Comfy-Org/workflow_templates/{t["revision"]}/templates/{name}',
             Path(name),t[role])
    def fetch(name):
        v=lock[name]
        for f,record in v["files"].items():
            dst=Path("ComfyUI/models")/f if name=="marigold" else Path("weights")/(name+"04")/f
            need(f'https://huggingface.co/{v["repo"]}/resolve/{v["revision"]}/{f}',dst,record)
    with ThreadPoolExecutor(4) as pool:
        tasks=[pool.submit(extension,k) for k in HUMAN]
        tasks += [pool.submit(fetch,k) for k in ("marigold",*HUMAN)]
        sp.run([sys.executable,"-m","pip","install","--no-cache-dir","-q",
                "-r","ComfyUI/requirements.txt","torch==2.16.0","torchvision==0.29.2",
                "transformers==5.27.1","safetensors==0.8.0","scipy==1.18.1","pillow==13.0.0",
                "opencv-python-headless==5.1.0.95","matplotlib","iopath","prettytable",
                "termcolor","accelerate","rich","timm"],check=True)
        for t in tasks:
            t.result()
    folder=HERE/"ComfyUI/models/sapiens2"
    folder.mkdir(exist_ok=True)
    for task in HUMAN:
        for size in ("0.4b","5b"):
            link=folder/f"sapiens2_{size}_{task}.safetensors"
            src=HERE/"weights"/(task+("04" if size=="0.4b" else ""))/"model.safetensors"
            if not link.exists():
                link.symlink_to(src)
            if link.resolve()!=src:
                raise ValueError("Check checkpoint")
    with open("versions.txt","w") as out:
        sp.run([sys.executable,"-m","pip","list","--format=freeze"],stdout=out,check=True)
    verify_imports()


def upstream():
    sys.path.insert(0,str(HERE/"meta"))
    from sapiens.dense.models import init_model
    return init_model


def comfy():
    sys.path.insert(0,str(HERE/"ComfyUI"))
    sys.argv=sys.argv[:1]
    import comfy.options
    comfy.options.enable_args_parsing()
    sys.argv.extend(["--offline","--disable-all-custom-nodes"])
    import nodes
    return nodes


def verify_imports():
    import torch
    if not torch.cuda.is_available():
        raise ValueError("No accelerator")
    for group in ("meta","kijai","marigold"):
        sp.run([sys.executable,"-u",__file__,"verify",group],check=True)
    print("READY",flush=True)


def check_stack(group):
    if group=="meta":
        upstream()
    elif group=="kijai":
        comfy()
        import kijai.nodes
    elif group=="marigold":
        comfy()
        from comfy_extras import nodes_cond, nodes_custom_sampler, nodes_marigold, nodes_model_advanced
    else:
        raise ValueError(group)
    print("Imports verified",group,flush=True)


def fingerprint(x):
    return hashlib.sha256(x.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def move(x,step):
    """Integer translation. X uses only black padding, Y extends the empty wall."""
    import torch
    dx,dy=step
    if dx:
        if not torch.equal(x[:,:,:,:dx],x[:,:,:,-dx:]):
            raise ValueError("No matching horizontal padding")
        x=torch.roll(x,dx,dims=-1)
    if dy:
        x=torch.nn.functional.pad(x[:,:,:-dy],(0,0,dy,0),mode="replicate")
    return x


def support(x):
    # Every non-padding column of the selected photo contains variation.
    # Measure after processing rather than guessing which side was rounded.
    import torch
    # Normalized black padding may have different values on each channel.
    cols=((x[0]-x[0,:,:,:1]).abs().amax((0,1))>.00001).nonzero().flatten()
    if not len(cols) or int(cols[-1])-int(cols[0])+1!=len(cols):
        raise ValueError("No contiguous photo")
    left=int(cols[0])
    right=x.shape[-1]-int(cols[-1])-1
    if abs(left-right)>1 or abs(len(cols)-x.shape[-2]*2/3)>1.1:
        raise ValueError(f"Unexpected padding {left}, {right}")
    return left,right


def build_meta(task,unused):
    import contextlib
    import cv2
    import io
    import torch
    category="render_people" if task=="pointmap" else "metasim_render_people"
    name=f"sapiens2_5b_{task}_{category}-1024x768.py"
    cfg=HERE/"meta/sapiens/dense/configs"/task/category/name
    stream=io.StringIO()
    init=upstream()
    with contextlib.redirect_stdout(stream):
        model=init(cfg,HERE/"weights"/task/"model.safetensors",device="cuda")
    if "Missing keys" in stream.getvalue() or "Unexpected keys" in stream.getvalue():
        raise ValueError(stream.getvalue()[:512])
    image=cv2.imread("image.png")
    data=model.data_preprocessor(model.pipeline(dict(img=image)))
    pixels=data["inputs"]
    pad=list(map(int,data["data_samples"]["meta"]["padding_size"]))
    if pad!=[*support(pixels),0,0]:
        raise ValueError("Mismatch with official padding")
    # Save the exact post-pipeline tensors, used again by Transformers.
    import numpy as np
    np.save(f"pixels_{task}.npy",pixels.float().cpu().numpy(),allow_pickle=False)
    def predict(row):
        x=move(pixels,row["shift"])
        out=model(x)
        if task=="pointmap":
            return out[0],float(out[1].item()),x
        return out,None,x
    return predict


def build_hf(task,unused):
    import torch
    from PIL import Image
    import numpy as np
    from h3_front_clean import load_human
    proc,model=load_human(task+"5")
    img=Image.open("image.png").convert("RGB")
    scalar=model.scale_head if task=="pointmap" else None
    def predict(row):
        h=row["height"]
        if row["path"]=="official":
            x=torch.from_numpy(np.load(f"pixels_{task}.npy",allow_pickle=False))
        elif row["path"]=="direct":
            x=proc(img,return_tensors="pt")["pixel_values"]
        else:
            x=tensor(img,proc,plan()["full"+str(h)+("flip" if row["flip"] else "")])
        if task=="pointmap":
            model.scale_head=scalar if h==1024 else torch.nn.Identity()
        x=move(x,row["shift"]).to("cuda")
        out=model(pixel_values=x)
        if task=="normal":
            return out.normals,None,x
        return out.pointmaps,float(out.scales.item()) if h==1024 else None,x
    return predict


def build_kijai(task,size):
    from PIL import Image
    import torch
    import numpy as np
    import comfy.model_management as mm
    from kijai.sapiens2.loader import load_sapiens2
    from kijai.nodes import to_model_input,_iter_chunks
    # A missing trainable layer would invalidate comparison against Meta.
    from unittest.mock import patch
    original=torch.nn.Module.load_state_dict
    def check(module,*args,**kw):
        report=original(module,*args,**kw)
        if report.missing_keys or report.unexpected_keys:
            raise ValueError(str(report)[:512])
        return report
    with patch.object(torch.nn.Module,"load_state_dict",check):
        patcher,kind=load_sapiens2(f"sapiens2_{size}_{task}.safetensors")
    if kind!=task:
        raise ValueError("Wrong task")
    mm.load_model_gpu(patcher)
    pixels=torch.from_numpy(np.array(Image.open("image.png").convert("RGB")))[None].float()/255
    data,shape,pad=to_model_input(pixels,device=patcher.load_device,dtype=torch.float16)
    if list(pad)!=[0,0,*support(data)] or list(shape)!=[8448,5632]:
        raise ValueError("Changed Kijai preprocessing")
    def predict(row):
        x=move(data,row["shift"])
        results=list(_iter_chunks(patcher,x,1,desc="One photo"))
        if len(results)!=1:
            raise ValueError("Check batch count")
        out=results[0][1]
        if task=="normal":
            return out,None,x
        return out[0],float(out[1].item()),x
    return predict


def human_output(predict,row):
    import torch
    raw,scalar,x=predict(row)
    if raw.shape!=x.shape or raw.shape[0]!=1 or raw.shape[2]!=row["height"]:
        raise ValueError("Changed output resolution")
    a=raw.float()
    if row["task"]=="normal":
        a=torch.nn.functional.normalize(a,dim=1,eps=1.e-8)
    if scalar is not None and not 0<scalar<1000:
        raise ValueError("Bad global scale")
    # Save canonical XYZ with the scalar separately. No export resampling.
    left,right=support(torch.roll(x,-row["shift"][0],dims=-1))
    return a[0].permute(1,2,0), dict(scalar=scalar,pad=[left,right],input=fingerprint(x),
                                   dtype=str(x.dtype),output=str(raw.dtype))


def template(data,task):
    """Read the actual proxy widget, including the normals override."""
    nodes=data["definitions"]["subgraphs"][0]["nodes"]
    by_kind={n["type"]:n["widgets_values"] for n in nodes if n.get("widgets_values")}
    widget=next(n["widgets_values"] for n in data["nodes"] if n.get("id")==24)
    if (len(widget)<8 or widget[:3]!=["euler","0.5, 0",task] or widget[7]!="img_to_img_velocity"
            or by_kind["ModelSamplingAuraFlow"][0]!=1.73
            or by_kind["LoraLoaderModelOnly"][1]!=1 or by_kind["UNETLoader"][1]!="default"):
        raise ValueError(f"Check Comfy template {widget}")
    model,lora,vae,condition=widget[3:7]
    for node,path in zip(("UNETLoader","LoraLoaderModelOnly","VAELoader","ConditioningLoader"),widget[3:7]):
        if path!=by_kind[node][0]:
            raise ValueError("Check model override")
    return dict(model=model,lora=lora,vae=vae,conditioning=condition,sampling=widget[7],
                sigmas=widget[1],sampler=widget[0],prediction=task,shift=1.73,strength=1.0)


def build_marigold(nodes,task):
    from PIL import Image
    import numpy as np
    import torch
    from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
    from comfy_extras.nodes_custom_sampler import (BasicGuider,DisableNoise,ManualSigmas,
                                                     KSamplerSelect,SamplerCustomAdvanced)
    from comfy_extras.nodes_cond import ConditioningLoader
    from comfy_extras.nodes_marigold import MarigoldV2PostProcess
    ref=configs()["templates"][task]
    path=Path(ref["name"])
    if digest(path)!=ref["sha256"]:
        raise ValueError("Template changed")
    params=template(json.loads(path.read_bytes()),task)
    model=nodes.UNETLoader().load_unet(params["model"],"default")[0]
    model=nodes.LoraLoaderModelOnly().load_lora_model_only(model,params["lora"],params["strength"])[0]
    model=ModelSamplingAuraFlow().patch_aura(model,params["shift"],params["sampling"])[0]
    vae=nodes.VAELoader().load_vae(params["vae"])[0]
    cond=ConditioningLoader.execute(params["conditioning"])[0]
    guide=BasicGuider.execute(model,cond)[0]
    noise=DisableNoise.execute()[0]
    sigmas=ManualSigmas.execute(params["sigmas"])[0]
    sampler=KSamplerSelect.execute(params["sampler"])[0]
    img=Image.open("image.png").convert("RGB")
    def predict(row):
        h=row["height"]
        photo=img.resize((h*2//3,h),Image.Resampling.LANCZOS)
        if row["flip"]:
            photo=photo.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        x=torch.from_numpy(np.array(photo))[None].float()/255
        enc=nodes.VAEEncode().encode(vae,x)[0]
        latent=SamplerCustomAdvanced.execute(noise,guide,sampler,sigmas,enc)[0]
        image=nodes.VAEDecode().decode(vae,latent)[0]
        post=MarigoldV2PostProcess.execute(image,task)[0].float()
        if image.shape!=x.shape or post.shape!=x.shape:
            raise ValueError("Resolution drift")
        info=dict(template=params,input=fingerprint(x),dtype=str(x.dtype),output=str(image.dtype))
        if task=="depth":
            # Keep raw relative log depth. Bright-near preview is a separate transform.
            gray=image[0].float().mean(-1)
            lo,hi=gray.min().item(),gray.max().item()
            if hi<=lo or not torch.allclose(post[0,:,:,0],(hi-gray)/(hi-lo),atol=.002):
                raise ValueError("Changed depth postprocess")
            return gray,dict(info,previewLimits=[lo,hi])
        return post[0]*2-1,info
    return predict


def job(group):
    import gc
    import traceback
    import numpy as np
    import torch
    if group not in GROUPS or digest(Path("image.png"))!=PHOTO or os.getenv("HF_HUB_OFFLINE")!="1":
        raise ValueError("Check worker")
    outdir=Path("returns")/group
    outdir.mkdir(parents=True)
    spec={k:v for k,v in planned().items() if v["group"]==group}
    report=dict(jobs=spec,source=PHOTO,versions=versions(),torch=torch.__version__,items={},failed={})
    path=outdir/"report.json"
    write(path,report)
    if group in ("kijai","marigold"):
        nodes=comfy()
    else:
        torch.backends.cuda.matmul.fp32_precision="ieee"
        torch.backends.cudnn.conv.fp32_precision="ieee"
    torch.manual_seed(12345)
    for task,size in dict.fromkeys((v["task"],v["size"]) for v in spec.values()):
        rows={k:v for k,v in spec.items() if (v["task"],v["size"])==(task,size)}
        try:
            if group=="marigold":
                load=build_marigold(nodes,task)
            else:
                fn={"hf":build_hf,"kijai":build_kijai,"meta":build_meta}[group]
                load=fn(task,size)
        except Exception as exc:
            traceback.print_exc()
            report["failed"].update({k:"load: "+str(exc)[:280] for k in rows})
            write(path,report)
            continue
        for key,row in rows.items():
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            print("Measuring",key,flush=True)
            try:
                with torch.inference_mode():
                    a,attr=load(row) if group=="marigold" else human_output(load,row)
                output=a.detach().float().cpu().contiguous().numpy()
                if not np.isfinite(output).all():
                    raise ValueError("Nonfinite return")
                target=outdir/(key+".npy")
                np.save(target,output,allow_pickle=False)
                report["items"][key]=dict(attr,shape=list(output.shape),sha256=digest(target),
                    seconds=round(time.monotonic()-start,3),peakMiB=int(torch.cuda.max_memory_allocated()/2**20))
                print("Saved",key,report["items"][key]["seconds"],report["items"][key]["peakMiB"],flush=True)
                del output,a
            except Exception as exc:
                traceback.print_exc()
                report["failed"][key]=str(exc)[:280]
            write(path,report)
        del load
        if group in ("kijai","marigold"):
            import comfy.model_management as mm
            mm.unload_all_models()
        gc.collect()
        torch.cuda.empty_cache()


def run():
    if digest(Path("image.png"))!=PHOTO or os.getenv("HF_HUB_OFFLINE")!="1":
        raise ValueError("Check source")
    folder=Path("returns")
    folder.mkdir()
    (folder/"versions.txt").write_bytes(Path("versions.txt").read_bytes())
    exits={}
    for group in GROUPS:
        print("Starting",group,flush=True)
        status=sp.run([sys.executable,"-u",__file__,"job",group])
        exits[group]=status.returncode
        print("Exit",group,status.returncode,flush=True)
        write(folder/"exit.json",exits)
    print("FINISHED",flush=True)


def check(folder):
    import numpy as np
    exits=json.loads((folder/"exit.json").read_bytes())
    if set(exits)!=set(GROUPS):
        raise ValueError("Incomplete run")
    report=dict(items={},failed={},reports={},exit=exits,env=digest(folder/"versions.txt"),
                source=PHOTO,versions=versions())
    for group in GROUPS:
        path=folder/group/"report.json"
        rec=json.loads(path.read_bytes())
        spec={k:v for k,v in planned().items() if v["group"]==group}
        got,bad=set(rec["items"]),set(rec["failed"])
        if (rec["jobs"]!=spec or rec["source"]!=PHOTO or rec["versions"]!=report["versions"]
            or got&bad or (got|bad)-set(spec) or (exits[group]==0 and (got|bad)!=set(spec))):
            raise ValueError("Changed outputs or inference plan")
        report["reports"][group]=digest(path)
        report["failed"].update(rec["failed"])
        for k in sorted(set(spec)-got-bad):
            report["failed"][k]="Worker stopped early"
        for k in sorted(got):
            item=rec["items"][k]
            f=path.parent/(k+".npy")
            if digest(f)!=item["sha256"]:
                raise ValueError("Digest mismatch "+k)
            a=np.load(f,mmap_mode="r",allow_pickle=False)
            h=spec[k]["height"]
            if group=="marigold":
                expected=[h,h*2//3]+([] if spec[k]["task"]=="depth" else [3])
                if item["template"]["prediction"]!=spec[k]["task"]:
                    raise ValueError("Incorrect template override")
            else:
                expected=[h,h*3//4,3]
                left,right=item["pad"]
                if min(left,right)<1 or abs(h/12-left-right)>1.1 or abs(left-right)>1:
                    raise ValueError("Incorrect padding")
            if (list(a.shape)!=expected or item["shape"]!=expected or a.dtype!=np.float32
                    or not np.isfinite(a).all()):
                raise ValueError("Invalid field "+k)
            report["items"][k]=item
    for task in HUMAN:
        meta,other=[report["items"].get(k) for k in (f"meta_{task}_0",f"hf_{task}_official")]
        if meta and other and meta["input"]!=other["input"]:
            raise ValueError("Different normalized tensors")
    return report


def remote(action,root,endpoint):
    from h3_pod import transport
    if root!=FOLDER:
        raise ValueError("Use the designated worker")
    ssh,scp,host=transport(endpoint,root)
    base="/root/native"
    def call(command):
        sp.run([*ssh,"cd "+base+" && "+command],check=True)
    if action=="setup":
        configs()
        sp.run([*ssh,"nvidia-smi --query-gpu=name,memory.total --format=csv && mkdir -p "+base],check=True)
        call("test ! -f setup.log && test ! -f image.png")
        sp.run([*scp,*[HERE/f for f in EXTRA],host+":"+base+"/"],check=True)
        call("test ! -f setup.log && python -m venv --system-site-packages --without-pip env && "
             "(nohup env/bin/python -u h3_front_native.py install >setup.log 2>&1 </dev/null &)")
    elif action=="logs":
        call("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; "
             "du -sh weights/* ComfyUI/models 2>/dev/null; tail -c 880 setup.log; "
             "if test -f run.log; then tail -c 1220 run.log; "
             "grep -E 'Error: |Exception: |Exit ' run.log | tail -10 | cut -c1-230; fi")
    elif action=="geometry":
        if digest(SOURCE)!=PHOTO:
            raise ValueError("Restore the covered photo")
        call("grep -qx READY setup.log && test ! -f run.log && test ! -d returns")
        cmd=" && ".join(f'test "$(sha256sum {k} | cut -d\' \' -f1)" = {v}' for k,v in versions().items())
        call(cmd)
        sp.run([*scp,SOURCE,host+":"+base+"/image.png"],check=True)
        call("test ! -f run.log && (nohup env HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 "
             "env/bin/python -u h3_front_native.py run >run.log 2>&1 </dev/null &)")
    elif action=="maps":
        call("grep -qx FINISHED run.log")
        if (root/"returns").exists():
            raise FileExistsError("Use the verified return")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            sp.run([*scp,"-r",host+":"+base+"/returns",tmp],check=True)
            folder=Path(tmp)/"returns"
            report=check(folder)
            folder.rename(root/"returns")
            print("Verified",len(report["items"]), "arrays. Errors",len(report["failed"]))
            for message in sorted(set(report["failed"].values())):
                print(message)
    else:
        raise ValueError("Check native worker stage")


if __name__=="__main__":
    if sys.argv[1:]==["--plan"]:
        configs()
        print(len(planned()),"predictions. No retries. One covered front.",PHOTO)
    elif sys.argv[1:]==["--check"]:
        data=check(FOLDER/"returns")
        print(len(data["items"]),"verified. Failures",data["failed"])
    elif HERE==Path("/root/native"):
        if sys.argv[1:]==["install"]:
            install()
        elif sys.argv[1:]==["run"]:
            run()
        elif len(sys.argv)==3 and sys.argv[1]=="verify":
            check_stack(sys.argv[2])
        elif len(sys.argv)==3 and sys.argv[1]=="job":
            job(sys.argv[2])
        else:
            raise ValueError("Unknown worker action")
    else:
        raise SystemExit("Local inspection only. Choose --plan or --check.")
