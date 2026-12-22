"""Two URGT grids, one covered photo. Save uncoloured depth and unpermuted XYZ arrays."""
import fcntl
import json
import os
from pathlib import Path
import math
import sys
import time

import numpy as np
from h3_urgt_setup import sha, LOCK, REVISION, HERE

WIDTH, HEIGHT = 5632, 8448
FILES = {"src/models/URGT.py":"2f99a8756b04302afc6ec31065c5e174c91205f55752f8491bfe04aac1b462ca",
         "src/external/vggt/models/aggregator_joint.py":"41f43fbdf4974f7be2a40d9c450343efa8579d4aee7fe742aa4637b5ad9564d5",
         "tools/infer.py":"eef1e758a7f184abf18e0e21663299fe9096005805e9017eb46faf5885b1fe1d"}


def starts(length, step):
    stride = step - int(step * .3)
    out = list(range(0, length-step+1, stride))
    if out[-1] + step < length:
        out.append(length-step)
    return out


def grid(job):
    if job == "standard":
        ph, pw = HEIGHT // 8, WIDTH // 8
        ys, xs = starts(HEIGHT, ph), starts(WIDTH, pw)
    elif job in {"dense","repeat"}:
        # Keep the native pixels. Evenly spaced overlapping 518px squares. The
        # only change to global positions is the actual row and column count.
        ph = pw = 518
        ys = np.rint(np.linspace(0, HEIGHT-ph, 18)).astype(int).tolist()
        xs = np.rint(np.linspace(0, WIDTH-pw, 12)).astype(int).tolist()
        if job == "repeat":
            ys[1:-1] = [y+16 for y in ys[1:-1]]
            xs[1:-1] = [x+16 for x in xs[1:-1]]
    else:
        raise ValueError("Unregistered grid")
    return dict(y=ys, x=xs, box=[pw,ph], network=[518,518], count=len(xs)*len(ys))


def verify(path, recipe):
    row = json.loads((path/"receipt.json").read_bytes())
    setup = json.loads((path/"setup.json").read_bytes())
    if (row["plan"]!=recipe or row["grid"]!=grid(recipe["job"]) or row["setup"]!=sha(path/"setup.json")
            or setup["versions"]!=sha(path/"versions.txt") or setup["revision"]!=REVISION
            or setup["files"]!=FILES or recipe["models"]!={k:v[1] for k,v in LOCK.items()}
            or not math.isfinite(row["seconds"]) or not 0 < row["seconds"] < 1800):
        raise ValueError("Check geometry provenance")
    for f, shape in (("normal.npy",(HEIGHT,WIDTH,3)), ("depth.npy",(HEIGHT,WIDTH))):
        if row["outputs"][f]!=sha(path/f):
            raise ValueError("Damaged result " + f)
        array = np.load(path/f,mmap_mode="r",allow_pickle=False)
        if array.dtype!=np.float32 or array.shape!=shape:
            raise ValueError("Wrong result shape/dtype " + f)
        for y in range(0,HEIGHT,128):
            a = array[y:y+128]
            if not np.isfinite(a).all() or (a.ndim==3 and np.max(np.abs(np.linalg.norm(a,axis=-1)-1))>.0005):
                raise ValueError("Invalid prediction " + f)
    return dict(seconds=row["seconds"], peak=row["peakGiB"], grid=row["grid"]["count"])


def predict(job):
    if (HERE != Path("/root/orla") or Path.cwd()!=HERE or os.getenv("THRUM_OFFLINE")
            or os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD")!="1" or os.environ.get("HF_HUB_OFFLINE")!="1"):
        raise ValueError("Run on the registered worker with verified local files")
    g = grid(job)
    recipe = json.loads(Path(job+".json").read_bytes())
    if (recipe["job"]!=job or recipe["code"]!=sha(__file__) or recipe["setup"]!=sha("h3_urgt_setup.py")
            or recipe["revision"]!=REVISION or recipe["retries"]!=0 or recipe["sha256"]!=sha("image.png")
            or recipe["models"]!={k:v[1] for k,v in LOCK.items()} or any(sha(p)!=v for p,v in FILES.items())):
        raise ValueError("Unverified geometry plan")
    import cv2
    import torch
    from tools import infer
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from torch.nn.functional import normalize
    from torch.nn import Module
    start = time.monotonic()
    out = Path(job)
    out.mkdir()
    torch.manual_seed(12345)
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    cv2.setNumThreads(4)

    def local_weight(url, *args, **kwargs):
        name = url.rsplit("/", 1)[-1]
        if name not in ("depth_anything_v2_vits.pth","metric_depth_vit_small_800k.pth") or sha(name)!=LOCK[name][1]:
            raise ValueError("Unexpected coarse weights")
        return torch.load(name, map_location="cpu", weights_only=True)
    torch.hub.load_state_dict_from_url = local_weight

    def stage(text):
        torch.cuda.synchronize()
        print(text, f"{time.monotonic()-start:.1f}s, {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)

    bgr = cv2.imread("image.png")
    if bgr.shape!=(HEIGHT,WIDTH,3):
        raise ValueError("Unregistered source resolution")
    rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    with torch.inference_mode():
        if job == "standard":
            coarse = infer.load_dav2_model("vits")
            z = infer.run_dav2(coarse,bgr)
            del coarse
            stage("Depth Anything V2 Small")
            # Import only the registered ViT. Importing the unused ConvNeXt
            # otherwise pulls in a timm HRNet requiring torch.jit.interface.
            import types
            package = types.ModuleType("mono.model.backbones")
            package.__path__ = [str(HERE/"src/external/metric3d_v2/mono/model/backbones")]
            sys.modules[package.__name__] = package
            from mono.model.backbones.ViT_DINO_reg import vit_small_reg
            package.vit_small_reg = vit_small_reg
            coarse = infer.load_metric3d_model("ViT-Small")
            n = infer.run_metric3d(coarse,rgb)
            del coarse
            stage("Metric3D v2 Small")
            np.save("depth_prior.npy",z)
            np.save("normal_prior.npy",n)
        else:
            old = json.loads(Path("standard/receipt.json").read_bytes())
            if old["plan"]["sha256"]!=recipe["sha256"] or any(sha(k)!=v for k,v in old["priors"].items()):
                raise ValueError("Check saved coarse estimates")
            z = np.load("depth_prior.npy",allow_pickle=False)
            n = np.load("normal_prior.npy",allow_pickle=False)
        del bgr
        torch.cuda.empty_cache()
        proc, h, w = infer.build_patch_processor(HEIGHT,WIDTH)
        proc.patch_shape = tuple(g["box"][::-1])
        if (h,w)!=(HEIGHT,WIDTH):
            raise ValueError("Unexpected resize")
        model = infer.build_urgt_model("ckpt_promask_best.pth",proc)
        assert all(head.intermediate_layer_idx==[4,11,17,23] for head in (model.vggt.depth_head,model.vggt.normal_head))
        if job!="standard":
            model.portrait_starts = (g["y"], g["x"])
            model.vggt.aggregator.portrait_grid = (len(g["y"]),len(g["x"]))
        stage("URGT loaded")
        image = torch.from_numpy(rgb.astype(np.float32)/255).permute(2,0,1).unsqueeze(0).to("cuda", torch.float16)
        depth = torch.from_numpy(z).unsqueeze(0).to("cuda",torch.float16)
        n = n.transpose(2,0,1).astype(np.float32)
        normal = torch.from_numpy(n / (np.linalg.norm(n,axis=0,keepdims=True)+1e-12)).unsqueeze(0).to("cuda",torch.float16)
        del n,z
        stage(f"{g['count']} windows")
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16), sdpa_kernel(
                [SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.CUDNN_ATTENTION]):
            _, raw = model(image_highres=image, coarse_depth=depth, coarse_normal=normal,
                           depth_valid_mask=torch.ones_like(depth), normal_valid_mask=torch.ones_like(normal))
        stage("Joint prediction")
        # Inference demo swaps red and blue before saving. Keep the actual output
        # order here. Establish camera axes from the independent normals offline.
        normal = normalize(raw["normal_pred"].squeeze(0).float(),dim=0)
        np.save(out/"depth.npy", raw["depth_pred"].squeeze().float().cpu().contiguous().numpy())
        np.save(out/"normal.npy", normal.permute(1,2,0).cpu().contiguous().numpy())
    info = dict(plan=recipe,setup=sha("setup.json"),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                seconds=round(time.monotonic()-start,3),peakGiB=round(torch.cuda.max_memory_allocated()/2**30,3),
                reservedGiB=round(torch.cuda.max_memory_reserved()/2**30,3),grid=g,channels="raw unit vectors",
                priors={f:sha(f) for f in ("depth_prior.npy","normal_prior.npy")},
                outputs={f:sha(out/f) for f in recipe["outputs"]})
    (out/"receipt.json").write_text(json.dumps(info,indent=2,sort_keys=True))
    stage("Saved")
    print("FINISHED",flush=True)


if __name__=="__main__":
    with open("gpu.lock","a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        predict(sys.argv[1])
