"""A single covered front, no photographer, solver or generator on the pod.

Use h3_session.py --front for the controller. A new measurement needs explicit
online work. Only the verified fields in the private bank enter offline replay.
"""
from concurrent.futures import ThreadPoolExecutor
import base64
import hashlib
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

from h3 import digest, write, HERE

PHOTO = "e1ecf502d168e24dd19a8a085963e5971d4d2984b7d27353f51ab8a95bbd70b9"
MODELS = "9bfc2d9e66a23e07bd9c2deb46f6299d682fe25103e2368d1098a219d8b654a7"
FOLDER = HERE.parents[1] / ".cache/body83/front-fields" if HERE.name == "83-body" else HERE
SOURCE = FOLDER.parent / "turn/blend48/image.png"
DAVID = "https://facesyntheticspubwedata.z6.web.core.windows.net/iccv-2025/models/multi-task-model-vitl16_384.onnx"
FILES = ("h3.py", "h3-models.json", "h3-turn-models.json", "h3_fields.py", "h3_colour.py",
         "h3_setup.py", "h3_front_sensor.py")
SIZES = (1024, 1536, 2048, 3072, 4096)


def plan():
    rows = {}
    for h in SIZES:
        # Keep the 2:3 aspect ratio, including the archived 682 x 1023 sample.
        width = 2 * (h // 3)
        for flip in (False, True):
            rows["full" + str(h) + ("flip" if flip else "")] = dict(
                height=h, width=3*h//4, shape=[width*3//2, width], flip=flip)
    # Centre and move identical pixel values along the long axis.
    for i, top in enumerate([0, 128, 256]):
        rows["shift"+str(i)] = dict(height=1024, width=768, shape=[768,512], top=top, flip=False)
    return rows


def expected():
    for name, row in plan().items():
        for task in ("normal", "pointmap"):
            if task == "pointmap" and "top" in row:
                continue
            yield task+"_"+name, [*row["shape"], 3] if task == "normal" else row["shape"]
    for name in ("full","flip","head"):
        yield "david_"+name, [512,512,5]


def versions():
    return {f: digest(HERE/f) for f in FILES}


def install():
    from h3_setup import extension
    def alternate():
        # Verify the original Azure blob's size and Content-MD5 before loading.
        path = Path("weights/david.onnx")
        path.parent.mkdir(exist_ok=True)
        sp.run(["curl","-fsS","--max-time","900","--proto","=https",DAVID,"-o",path],check=True)
        with path.open("rb") as src:
            code = hashlib.file_digest(src,"md5").digest()
        if path.stat().st_size != 1380619058 or base64.b64encode(code) != b"y0Rhl0AXFLG9KDDlRD2XiQ==":
            raise ValueError("Check upstream DAViD checkpoint")
        print("Verified DAViD",digest(path),flush=True)

    if digest(HERE/"h3-turn-models.json") != MODELS:
        raise ValueError("Different field configuration")
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(extension, task) for task in ("normal","pointmap")] + [pool.submit(alternate)]
        sp.run([sys.executable,"-m","pip","install","--no-cache-dir","-q",
                "transformers==5.27.1","torch==2.16.0","torchvision==0.29.2",
                "safetensors==0.8.0","scipy==1.18.1","pillow==13.0.0",
                "opencv-python-headless==5.1.0.95","onnxruntime","requests"],check=True)
        for job in jobs:
            job.result()
    print("READY",flush=True)


def tensor(img, processor, spec):
    from PIL import Image
    import torch.nn.functional as F
    h, w = spec["height"], spec["width"]
    processor.size = {"height":h,"width":w}
    if not processor.do_pad:
        raise ValueError("Check symmetric padding")
    if "top" in spec:
        base = img.resize((512,768),Image.Resampling.LANCZOS)
        val = processor(base, do_resize=False, return_tensors="pt")["pixel_values"]
        top = spec["top"]
        # Replicate only background pixels. Never paste other observations.
        val = F.pad(val, (128,128,top,256-top), mode="replicate")
    else:
        dst = [i*2 for i in spec["shape"][::-1]]
        base = img.resize(dst, Image.Resampling.LANCZOS)
        if spec["flip"]:
            base = base.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        val = processor(base, return_tensors="pt")["pixel_values"]
    if tuple(val.shape) != (1,3,h,w):
        raise ValueError("The processor silently changed the requested resolution")
    return val


def predict(img, processor, model, task, spec):
    with_tensor = tensor(img,processor,spec)
    output = model(pixel_values=with_tensor.to("cuda"))
    channel = "normals" if task=="normal" else "pointmap"
    shape = spec["shape"]
    if "top" in spec:
        a = processor.post_process_normal_estimation(output,do_remove_padding=False)[0][channel]
        if tuple(a.shape) != (3,1024,768):
            raise ValueError("Changed model output grid")
        a = a[:,spec["top"]:spec["top"]+768,128:640]
    else:
        post = getattr(processor, "post_process_"+task+"_estimation")
        a = post(output, source_sizes=[[2*s for s in shape]], target_sizes=[shape])[0][channel]
    return (a.permute(1,2,0) if task=="normal" else a[2]).float().cpu().numpy()


def compare_david(original, save):
    """Match the BGR [0,1] square input and preserve all three raw channels.

    See microsoft/DAViD at 20a3eb66, runtime/{utils,pixelwise_estimator,
    multi_task_estimator}. Foreground, depth and normals share one inference.
    """
    import cv2
    import numpy as np
    import onnxruntime as rt
    session = rt.InferenceSession("weights/david.onnx", providers=["CPUExecutionProvider"])
    entry = session.get_inputs()[0]
    for key in ["full","flip","head"]:
        start = time.monotonic()
        img = original.crop((2062,0,3598,2048)) if key == "head" else original
        # Match the public demo's repeated reductions before the final resize.
        bgr = np.asarray(img)[:,:,::-1]
        if key == "flip":
            bgr = bgr[:,::-1]
        a = bgr.astype("f")/255.
        d = (a.shape[0]-a.shape[1])//2
        a = cv2.copyMakeBorder(a,0,0,d,d,cv2.BORDER_REPLICATE)
        while len(a)>1536:
            a = cv2.pyrDown(a)
        x = cv2.resize(a,(512,512),interpolation=cv2.INTER_LINEAR).transpose(2,0,1)[None]
        z, n, fg = session.run(None,{entry.name:x})
        arr = np.dstack((z.squeeze(),n[0].transpose(1,2,0),fg.squeeze()))
        save("david_"+key, arr, start)


def run():
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from h3_fields import load
    if digest(Path("image.png"))!=PHOTO or digest(Path("h3-turn-models.json"))!=MODELS:
        raise ValueError("Unexpected photo or model")
    if not torch.cuda.is_available():
        raise ValueError("Use the designated GPU worker")
    folder=Path("result")
    folder.mkdir()
    img=Image.open("image.png").convert("RGB")
    if img.size!=(5632,8448):
        raise ValueError("Unexpected framing")
    receipt=dict(source=PHOTO, plan=plan(), versions=versions(), torch=torch.__version__,
                 transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                 david=digest(Path("weights/david.onnx")), items={}, failed={})
    torch.manual_seed(12345)

    def save(key, array, start):
        seconds=round(time.monotonic()-start,3)
        if list(array.shape)!=dict(expected())[key] or not np.isfinite(array).all():
            raise ValueError("Invalid prediction "+key)
        path=folder/(key+".npy")
        np.save(path,array.astype("<f4"),allow_pickle=False)
        receipt["items"][key]=dict(seconds=seconds,shape=list(array.shape),sha256=digest(path),
                                  peakMiB=int(torch.cuda.max_memory_allocated()/2**20))
        print(key,receipt["items"][key],flush=True)
        write(folder/"measurements.json",receipt)

    for task in ("normal","pointmap"):
        processor, model=load(task)
        with torch.inference_mode():
            for name, spec in plan().items():
                key=task+"_"+name
                if key not in dict(expected()):
                    continue
                torch.cuda.reset_peak_memory_stats()
                start=time.monotonic()
                try:
                    save(key,predict(img,processor,model,task,spec),start)
                except (RuntimeError, ValueError) as err:
                    receipt["failed"][key]=str(err)[:300]
                    print("Failed",key,str(err)[:300],flush=True)
                torch.cuda.empty_cache()
        del processor,model
        torch.cuda.empty_cache()
    compare_david(img,save)
    write(folder/"measurements.json",receipt)
    print("FINISHED",flush=True)


def verify(folder, *, code=None):
    import numpy as np
    record = json.loads((folder/"measurements.json").read_bytes())
    if (record["source"]!=PHOTO or record["plan"]!=plan() or
            record["versions"]["h3-turn-models.json"]!=MODELS or
            (code is not None and record["versions"]!=code)):
        raise ValueError("Mismatched capture, schedule or code")
    items, failed = record["items"], record["failed"]
    if set(items)&set(failed) or set(expected_key for expected_key,_ in expected())!=set(items)|set(failed):
        raise ValueError("Inconsistent attempts")
    for key, shape in expected():
        if key in failed:
            continue
        path = folder / (key+".npy")
        v = np.load(path,allow_pickle=False,mmap_mode="r")
        if (v.dtype!=np.float32 or list(v.shape)!=shape or items[key]["shape"]!=shape
                or digest(path)!=items[key]["sha256"] or not np.isfinite(v).all()):
            raise ValueError("Invalid return "+key)
    return record


def remote(action, root, endpoint):
    from h3_pod import transport
    if root!=FOLDER:
        raise ValueError("Use the separate front receipt folder")
    ssh,scp,host=transport(endpoint,root)
    base="/root/front"
    def call(command):
        sp.run([*ssh,"cd "+base+" && "+command],check=True)

    if action=="setup":
        sp.run([*ssh,"nvidia-smi --query-gpu=name,memory.total --format=csv && mkdir -p "+base],check=True)
        sp.run([*scp,*[HERE/f for f in FILES],host+":"+base+"/"],check=True)
        call("test ! -f setup.log && python -m venv --system-site-packages --without-pip env && "
             "(nohup env/bin/python -u h3_front_sensor.py install >setup.log 2>&1 </dev/null &)")
    elif action=="logs":
        call("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; "
             "du -sh weights/* 2>/dev/null; tail -c 900 setup.log; "
             "if test -f run.log; then tail -c 1700 run.log; fi")
    elif action=="geometry":
        if digest(SOURCE)!=PHOTO:
            raise ValueError("Restore the selected covered front")
        call("grep -qx READY setup.log && test ! -f run.log")
        sp.run([*scp,SOURCE,host+":"+base+"/image.png"],check=True)
        call("test ! -f run.log && (nohup env HF_HUB_OFFLINE=1 env/bin/python -u "
             "h3_front_sensor.py run >run.log 2>&1 </dev/null &)")
    elif action=="maps":
        call("grep -qx FINISHED run.log")
        if (root/"result").exists():
            raise FileExistsError("Use the saved result")
        # A transfer cannot trigger inference. Never accept partially copied data.
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            sp.run([*scp,"-r",host+":"+base+"/result",tmp],check=True)
            folder=Path(tmp)/"result"
            report=verify(folder,code=versions())
            folder.rename(root/"result")
            print("Verified",len(report["items"]),"arrays",report["failed"])


if __name__=="__main__":
    if sys.argv[1:]==["--plan"]:
        print(len(list(expected())),"predictions, no retries. One original.",PHOTO)
        print(json.dumps(plan(),indent=2))
    elif sys.argv[1:]==["--check"]:
        data=verify(FOLDER/"result")
        print(len(data["items"]),"verified. Failures",data["failed"])
    elif HERE==Path("/root/front") and sys.argv[1:]==["install"]:
        install()
    elif HERE==Path("/root/front") and sys.argv[1:]==["run"]:
        run()
    else:
        raise SystemExit("Local inspection only. Choose --plan or --check.")
