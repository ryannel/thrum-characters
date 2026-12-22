"""Direct front decoder controls. Nothing here modifies a prediction."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

from h3 import digest, write, HERE
from h3_front_sensor import PHOTO, FOLDER, versions, tensor, plan

WEIGHTS = {
    "normal1": ("facebook/sapiens2-normal-1b", "3480505c6690732dfdc91e7078213dba14844ab3",
                "bf2f959c8e6f1c0a12ea42008857d828709a64073e6bd302516519382948d830",
                "74283c838275d30022149e14b1512797c35c95b971f74a43fc010f1dd15ea012"),
    "pointmap1": ("facebook/sapiens2-pointmap-1b", "54215eb82a4d9cbeabdc5c2c2e1b09086212e6f1",
                  "0ce345ea5cbad3e00721afd5482810ab58e912fc6dff23eb1e6d4b2147a8bd5d",
                  "8080030066063231a47f02ce65b9ae27d7f7510d6320c4842f815620c832ec00"),
    "mono": ("depth-anything/DA3MONO-LARGE", "f465978e618db8cc79c83b8bbf24964857db1875",
             "649809acdfe99631293430bfb8bcd85620a1bba47bb4e27689bd204c645a4204",
             "7a799a7f95eb8d4c404c2ca8be3dc3276b350a417ddc4420db72ba850cc0e960")
}
DA3 = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
ARCHIVE = "98aa2dd53ab44b96cef5190ae4841c6ae51797d099b784e08e12a1a55bd3a69b"
PRE = "680b7a391a611be5999f961c99226daa3d79c2f9081d43ec50746d4830728506"


def download(url, path, sha):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp=path.with_suffix(".part")
        sp.run(["curl","-fsSL","--proto","=https","--max-time","900",url,"-o",tmp],check=True)
        if digest(tmp)!=sha:
            raise ValueError("Unverified file "+str(path))
        tmp.replace(path)
    elif digest(path)!=sha:
        raise ValueError(str(path))
    print("Verified",path,flush=True)


def fetch(name):
    repo, rev, config, weights=WEIGHTS[name]
    files={"config.json":config,"model.safetensors":weights}
    if name!="mono":
        files["preprocessor_config.json"]=PRE
    for f, sha in files.items():
        download(f"https://huggingface.co/{repo}/resolve/{rev}/{f}",Path("weights")/name/f,sha)


def mono():
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0,str(HERE/"da3"/"src"))
    from depth_anything_3.cfg import create_object,load_config
    model=create_object(load_config(str(HERE/"da3/src/depth_anything_3/configs/da3mono-large.yaml")))
    state=load_file("weights/mono/model.safetensors")
    clean={k.removeprefix("model."):v for k,v in state.items()}
    if not state or len(clean)!=len(state):
        raise ValueError("DA3 weights changed")
    model.load_state_dict(clean,strict=True)
    return model.eval().to(torch.float32)


def install():
    with ThreadPoolExecutor(3) as pool:
        tasks=[pool.submit(fetch,k) for k in WEIGHTS]
        download("https://codeload.github.com/ByteDance-Seed/Depth-Anything-3/tar.gz/"+DA3,
                 Path("da3.tar.gz"),ARCHIVE)
        Path("da3").mkdir(exist_ok=True)
        sp.run(["tar","-xzf","da3.tar.gz","-C","da3","--strip-components=1",
                "Depth-Anything-3-"+DA3+"/src/depth_anything_3"],check=True)
        sp.run([sys.executable,"-m","pip","install","--no-deps","--no-cache-dir","-q",
                "antlr4-python3-runtime==4.9.3","omegaconf==2.3.0","addict==2.4.0","einops==0.8.1"],check=True)
        for job in tasks:
            job.result()
    verify_load()


def verify_load():
    import torch
    import hashlib
    # Torch 2.16 removed the optional script compiler. Use the same function in
    # eager mode. This helper concerns camera transforms, unused by DA3Mono.
    path=Path("da3/src/depth_anything_3/utils/geometry.py")
    if not hasattr(torch.jit,"script"):
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!="3d67391f2eeed57ee5d07387947dea7a5d99fc0ce0a63c6890485183c851c29b":
            raise ValueError("Check upstream geometry module")
        path.write_bytes(data.replace(b"@torch.jit.script\n",b""))
    mono()
    print("READY",flush=True)


def schedule():
    for task in ("pointmap","normal"):
        for suffix in ("default","fp32","dx1","dx2","dx3"):
            yield task+"5_"+suffix,[1024,768,3]
        for suffix in ("fp32","flip"):
            yield task+"1_"+suffix,[1024,768,3]
    for h in (504,1008,2016):
        for suffix in ("fp32","flip"):
            yield f"mono{h}_"+suffix,[h,2*h//3]


def load_human(key):
    import torch
    from transformers import (AutoImageProcessor, AutoModelForNormalEstimation,
                              AutoModelForPointmapEstimation)
    folder=Path("weights")/(key[:-1] if key.endswith("5") else key)
    auto=AutoModelForNormalEstimation if key.startswith("normal") else AutoModelForPointmapEstimation
    return (AutoImageProcessor.from_pretrained(folder,local_files_only=True),
            auto.from_pretrained(folder,local_files_only=True,dtype=torch.float32).eval().to("cuda"))


def predict(source,model,processor,name,shape):
    import numpy as np
    import cv2
    import torch
    family,mode=name.split("_")
    if family.startswith("mono"):
        # Native multiple-of-14 grid and the official InputProcessor normalization.
        pixels=cv2.resize(np.asarray(source),shape[::-1],interpolation=cv2.INTER_AREA)
        if mode=="flip":
            pixels=pixels[:,::-1]
        x=torch.tensor(pixels.copy(),device="cuda",dtype=torch.float32)/255
        x=(x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])
        return model(x.permute(2,0,1)[None,None]).depth.squeeze(),None
    pixels=tensor(source,processor,plan()["full1024"+("flip" if mode=="flip" else "")])
    if mode.startswith("dx"):
        # Move the exact input horizontally inside the existing padded support.
        pixels=torch.roll(pixels,int(mode[-1]),dims=-1)
    result=model(pixel_values=pixels.to("cuda"))
    if family.startswith("normal"):
        return result.normals[0].permute(1,2,0),None
    return result.pointmaps[0].permute(1,2,0),float(result.scales.item())


def run():
    from PIL import Image
    import numpy as np
    import torch
    if not torch.cuda.is_available() or digest(Path("image.png"))!=PHOTO:
        raise ValueError("Check input and device")
    folder=Path("direct")
    folder.mkdir()
    torch.manual_seed(12345)
    source=Image.open("image.png").convert("RGB")
    rec=dict(source=PHOTO,code=digest(Path(__file__)),versions=versions(),torch=torch.__version__,
             da3=DA3,items={},failed={})
    # Explicitly compare against the original backend defaults, even when
    # already IEEE. Do not mix PyTorch's legacy TF32 flags with its new API.
    mat=torch.backends.cuda.matmul
    conv=torch.backends.cudnn.conv
    default=(mat.fp32_precision,conv.fp32_precision)
    rec["defaults"]=list(default)
    for key in ("pointmap5","pointmap1","normal5","normal1","mono"):
        if key=="mono":
            processor,model=None,mono().to("cuda")
        else:
            processor,model=load_human(key)
        for name,shape in schedule():
            if not name.startswith(key):
                continue
            start=time.monotonic()
            mat.fp32_precision,conv.fp32_precision=default if name.endswith("_default") else ("ieee","ieee")
            torch.cuda.reset_peak_memory_stats()
            try:
                with torch.inference_mode():
                    arr,scale=predict(source,model,processor,name,shape)
                    arr=arr.float().cpu().numpy()
                if list(arr.shape)!=shape or not np.isfinite(arr).all():
                    raise ValueError(f"{name} unexpected shape {arr.shape} or invalid")
                path=folder/(name+".npy")
                np.save(path,arr.astype("<f4"),allow_pickle=False)
                rec["items"][name]=dict(scale=scale,sha256=digest(path),
                     seconds=round(time.monotonic()-start,3),peakMiB=int(torch.cuda.max_memory_allocated()/2**20))
                print(name,rec["items"][name],flush=True)
            except (RuntimeError,ValueError) as exc:
                rec["failed"][name]=str(exc)[:240]
                print("Failed",name,rec["failed"][name],flush=True)
            write(folder/"measurements.json",rec)
        del model
        torch.cuda.empty_cache()
    print("FINISHED",flush=True)


def check(folder):
    import numpy as np
    rec=json.loads((folder/"measurements.json").read_bytes())
    if (rec["source"]!=PHOTO or rec["versions"]!=versions() or rec["da3"]!=DA3 or
            rec["code"]!=digest(Path(__file__)) or set(rec["items"])&set(rec["failed"]) or
            set(rec["items"])|set(rec["failed"])!=set(dict(schedule()))):
        raise ValueError("Invalid prediction manifest")
    for name,item in rec["items"].items():
        path=folder/(name+".npy")
        x=np.load(path,allow_pickle=False,mmap_mode="r")
        if (list(x.shape)!=dict(schedule())[name] or x.dtype!=np.float32 or
                not np.isfinite(x).all() or digest(path)!=item["sha256"] or
                (name.startswith("pointmap") and not (0<item["scale"]<1e6))):
            raise ValueError("Bad raw field "+name)
    return rec


def remote(action,root,endpoint):
    from h3_pod import transport
    if root!=FOLDER:
        raise ValueError("Use the dedicated front bank")
    ssh,scp,host=transport(endpoint,root)
    base="/root/front"
    def call(command):
        sp.run([*ssh,"cd "+base+" && "+command],check=True)
    filename="h3_front_clean.py"
    if action=="probeinstall":
        call("test ! -f probe-install.log")
        sp.run([*scp,HERE/filename,host+":"+base+"/"],check=True)
        call("test ! -f probe-install.log && (nohup env/bin/python -u h3_front_clean.py "
             "install >probe-install.log 2>&1 </dev/null &)")
    elif action=="probeverify":
        call("grep -q 'torch.jit' probe-install.log && test ! -f probe.log")
        sp.run([*scp,HERE/filename,host+":"+base+"/"],check=True)
        call("test ! -f probe.log && (nohup env/bin/python -u h3_front_clean.py "
             "verify >>probe-install.log 2>&1 </dev/null &)")
    elif action=="probelog":
        call("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; "
             "tail -c 880 probe-install.log; if test -f probe.log; then tail -c 1280 probe.log; fi")
    elif action=="probeinput":
        call("grep -qx READY probe-install.log && test ! -f probe.log && "
             "timeout 300 sh -c 'until grep -qx FINISHED scale.log; do sleep 3; done'")
        sp.run([*scp,HERE/filename,host+":"+base+"/"],check=True)
        call("test ! -f probe.log && (nohup env HF_HUB_OFFLINE=1 env/bin/python -u "
             "h3_front_clean.py run >probe.log 2>&1 </dev/null &)")
    elif action=="probereturn":
        call("grep -qx FINISHED probe.log")
        if (root/"direct").exists():
            raise FileExistsError("Use the saved result")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            sp.run([*scp,"-r",host+":"+base+"/direct",tmp],check=True)
            folder=Path(tmp)/"direct"
            report=check(folder)
            folder.rename(root/"direct")
            print("Verified",len(report["items"]),"arrays",report["failed"])


if __name__=="__main__":
    if sys.argv[1:]==["--plan"]:
        print(len(dict(schedule())),"predictions. No retries. One covered front.",PHOTO)
    elif sys.argv[1:]==["--check"]:
        data=check(FOLDER/"direct")
        print(len(data["items"]),"verified. Failures",data["failed"])
    elif sys.argv[1:]==["install"] and HERE==Path("/root/front"):
        install()
    elif sys.argv[1:]==["verify"] and HERE==Path("/root/front"):
        verify_load()
    elif sys.argv[1:]==["run"] and HERE==Path("/root/front"):
        run()
    else:
        raise SystemExit("Local inspection only. Choose --plan or --check.")
