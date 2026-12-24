"""On the private worker, measure the generated photos at fixed normalized scales."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import time
import re
from PIL import Image, ImageOps
import numpy as np
from worker import download, sha, SERVER
import requests

PINS = Path("h3-turn-models.json")
SENSORS = ("pose", "normal", "pointmap")


def setup():
    specs = json.loads(PINS.read_bytes())

    def install(task):
        entry = specs[task]
        home = (
            "https://huggingface.co/"
            + entry["repo"]
            + "/resolve/"
            + entry["revision"]
            + "/"
        )
        for k, d in entry["files"].items():
            download(Path("weights") / task / k, home + k, d)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(install, SENSORS))


def windows(size, pose):
    """Match study 98 framing at any input size, including a 48 MP render."""
    w, h = size
    if w * 3 != h * 2 or pose.shape != (63, 3):
        raise ValueError((size, pose.shape))
    unit = h / 8448
    pt = pose[:, :2] * size

    def box(p, width):
        width = max(6, round(width * unit / 6) * 6)
        height = 4 * width // 3
        xy = ((p.min(0) + p.max(0)) * 0.5).round().astype(int)
        x, y = np.clip(xy - [width // 2, height // 2], 0, [w - width, h - height])
        return list(map(int, (x, y, x + width, y + height)))

    return {
        "full": [0, 0, w, h],
        "_crop": [
            round(x) for x in (w / 2 - h * 0.18, h * 0.135, w / 2 + h * 0.18, h * 0.615)
        ],
        "_head": box(pt[1:3] + [0, 90 * unit], 1536),
        "_hand": box(pt[21:42], 1152),
        "_other": box(pt[42:63], 1152),
        "_footA": box(pt[[13, 15, 16, 17]], 1536),
        "_footB": box(pt[[14, 18, 19, 20]], 1536),
    }


def sensors(task):
    import torch
    import transformers as tr

    base = Path("weights") / task
    names = dict(
        pose="Sapiens2ForPoseEstimation",
        normal="Sapiens2ForNormalEstimation",
        pointmap="Sapiens2ForPointmapEstimation",
    )
    model = (
        getattr(tr, names[task])
        .from_pretrained(
            base, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda")
    )
    proc = tr.AutoImageProcessor.from_pretrained(base, local_files_only=True)

    @torch.inference_mode()
    def apply(im, shape):
        if task == "pose":
            boxes = [[[0.0, 0.0, float(im.width), float(im.height)]]]
            inputs = proc(im, boxes=boxes, return_tensors="pt").to("cuda")
            pred = proc.post_process_pose_estimation(model(**inputs), boxes=boxes)[0][0]
            xy = pred["keypoints"].cpu().numpy()[:63] / np.array(im.size)
            return np.column_stack(
                [xy, pred["scores"].cpu().numpy().reshape(-1)[:63]]
            ).astype("float32")
        data = proc(im, return_tensors="pt").to("cuda")
        outputs = model(**data)
        post = getattr(proc, "post_process_" + task + "_estimation")
        result = post(outputs, source_sizes=[im.size[::-1]], target_sizes=[shape])[0]
        v = (
            result[{"normal": "normals", "pointmap": "pointmap"}[task]]
            .permute(1, 2, 0)
            .float()
            .cpu()
            .numpy()
        )
        if v.shape != (*shape, 3) or not np.isfinite(v).all():
            raise ValueError("Check measurement")
        return v

    return apply


def crop(im, box, suffix):
    src = im.crop(box)
    if suffix == "full":
        src = src.resize((1364, 2046), Image.Resampling.LANCZOS)
    if suffix == "_crop":
        src = src.resize((1152, 1536), Image.Resampling.LANCZOS)
    return src


def capture(kind, names):
    import torch
    import gc
    import transformers as tr

    if kind not in ("whole", "portrait", "quick"):
        raise ValueError(kind)
    if not torch.cuda.is_available():
        raise RuntimeError("No accelerator")
    print(torch.__version__, tr.__version__, flush=True)
    requests.post(
        SERVER + "/free", json={"unload_models": True, "free_memory": True}, timeout=20
    ).raise_for_status()
    torch.manual_seed(12345)
    for k in names:
        if not re.fullmatch("[a-z][a-z0-9_]{0,49}", k):
            raise ValueError(k)
        root = Path(k)
        if sha(root / "image.png") != (root / "digest").read_text():
            raise ValueError("Invalid source")
        (root / kind).mkdir(exist_ok=True)
    for task in SENSORS:
        if kind == "portrait" and task == "pose":
            continue
        start = time.monotonic()
        active = [k for k in names if not (Path(k) / kind / (task + ".json")).is_file()]
        if not active:
            continue
        apply = sensors(task)
        print("loaded", task, round(time.monotonic() - start, 2), flush=True)
        for k in active:
            start = time.monotonic()
            root = Path(k)
            dest = root / kind
            im = Image.open(root / "image.png").convert("RGB")
            if task == "pose":
                cells = {"full": [0, 0, *im.size]}
            elif kind == "portrait":
                cells = {"full": [0, 0, *im.size]}
            else:
                with np.load(dest / "pose.npz") as d:
                    pose = d["pose"]
                cells = windows(im.size, pose)
                if kind == "quick":
                    cells = {i: cells[i] for i in ("full", "_head", "_crop")}
            arrays = {}
            regions = {}
            for suffix, box in cells.items():
                source = crop(im, box, suffix) if kind != "portrait" else im
                out = (
                    (1023, 682)
                    if suffix == "full" and kind != "portrait"
                    else (1024, 768)
                )
                regions[suffix] = dict(box=box, size=out[::-1], input=source.size)
                key = task if suffix == "full" else task + suffix
                arrays[key] = apply(source, out)
                if kind == "portrait":
                    flip = apply(ImageOps.mirror(source), out)[:, ::-1].copy()
                    flip[:, :, 0] *= -1
                    arrays[key + "_flip"] = flip
            file = dest / (task + ".npz")
            with file.with_suffix(".part").open("xb") as h:
                np.savez_compressed(h, **arrays)
            file.with_suffix(".part").replace(file)
            rec = dict(
                source=sha(root / "image.png"),
                models=sha(PINS),
                data=sha(file),
                regions=regions,
                seconds=round(time.monotonic() - start, 3),
                torch=torch.__version__,
                transformers=tr.__version__,
            )
            with file.with_suffix(".json").open("x") as f:
                json.dump(rec, f, sort_keys=True)
            print(k, task, rec["seconds"], flush=True)
        del apply
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1:] == ["setup"]:
        setup()
    else:
        capture(sys.argv[1], sys.argv[2:])
