"""On the private worker, measure the generated photos at fixed normalized scales."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import time
import re
from PIL import Image, ImageOps
import numpy as np
import hashlib
from functools import lru_cache
from typing import NamedTuple
from io import BytesIO

PINS = Path(__file__).with_name("h3-turn-models.json")
if not PINS.exists():
    PINS = Path(__file__).resolve().parents[1] / "83-body/h3-turn-models.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


SENSORS = ("pose", "normal", "pointmap")


def setup():
    from worker import download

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
        "_knees": box(pt[11:13], 2232),
        "_kneeA": box(pt[11:12], 1362),
        "_kneeB": box(pt[12:13], 1362),
    }


@lru_cache(maxsize=24)
def _verified(path, mtime, size, expected):
    if sha(path) != expected:
        raise ValueError(f"Different weights at {path}")


def sensors(task, weights=Path("weights"), device="cuda"):
    import torch
    import transformers as tr

    base = weights / task
    for name, pin in json.loads(PINS.read_bytes())[task]["files"].items():
        p = base / name
        info = p.stat()
        _verified(p, info.st_mtime_ns, info.st_size, pin)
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
        .to(device)
    )
    proc = tr.AutoImageProcessor.from_pretrained(base, local_files_only=True)

    @torch.inference_mode()
    def apply(im, shape):
        if task == "pose":
            boxes = [[[0.0, 0.0, float(im.width), float(im.height)]]]
            inputs = proc(im, boxes=boxes, return_tensors="pt").to(device)
            pred = proc.post_process_pose_estimation(model(**inputs), boxes=boxes)[0][0]
            xy = pred["keypoints"].cpu().numpy()[:63] / np.array(im.size)
            return np.column_stack(
                [xy, pred["scores"].cpu().numpy().reshape(-1)[:63]]
            ).astype("float32")
        data = proc(im, return_tensors="pt").to(device)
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


class Plate(NamedTuple):
    root: Path
    rgb: Image.Image | None
    digest: str


def readings(task, kind, im, dest, apply):
    if task == "pose" or kind in ("portrait", "motion"):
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
        out = (1023, 682) if suffix == "full" and kind != "portrait" else (1024, 768)
        regions[suffix] = dict(box=box, size=out[::-1], input=source.size)
        key = task if suffix == "full" else task + suffix
        arrays[key] = apply(source, out)
        if kind in ("portrait", "motion") and task in ("normal", "pointmap"):
            flip = apply(ImageOps.mirror(source), out)[:, ::-1].copy()
            flip[:, :, 0] *= -1
            arrays[key + "_flip"] = flip
    return arrays, regions


def pending(plate, kind, task):
    dest = plate.root / kind
    dest.mkdir(exist_ok=True)
    rec = dest / (task + ".json")
    if not rec.is_file():
        return True
    args = json.loads(rec.read_bytes())
    if (
        args["source"] != plate.digest
        or args["models"] != sha(PINS)
        or args["data"] != sha(rec.with_suffix(".npz"))
    ):
        raise ValueError(f"Cannot reuse {rec}")
    return False


def measure(kind, items, load=sensors, before=lambda: None):
    """Batch by model, retain each source in its own camera coordinates."""
    import torch
    import gc
    import transformers as tr

    for plate in items:
        if sha(plate.root / "image.png") != plate.digest:
            raise ValueError("Stale source")
    cameras = [
        (p, kind[p.root.name] if isinstance(kind, dict) else kind) for p in items
    ]
    if any(mode not in ("whole", "quick", "portrait", "motion") for _, mode in cameras):
        raise ValueError("Check capture mode")
    for task in SENSORS:
        active = [
            (p, mode)
            for p, mode in cameras
            if (task != "pose" or mode != "portrait") and pending(p, mode, task)
        ]
        if not active:
            continue
        before()
        apply = load(task)
        try:
            for plate, mode in active:
                start = time.monotonic()
                dest = plate.root / mode
                im = (
                    plate.rgb
                    if plate.rgb is not None
                    else Image.open(plate.root / "image.png").convert("RGB")
                )
                arrays, regions = readings(task, mode, im, dest, apply)
                file = dest / (task + ".npz")
                tmp = file.with_suffix(".part")
                with tmp.open("wb") as fd:
                    np.savez_compressed(fd, **arrays)
                if file.exists() and sha(tmp) != sha(file):
                    raise ValueError("Different staged output")
                tmp.replace(file)
                rec = dict(
                    source=plate.digest,
                    models=sha(PINS),
                    data=sha(file),
                    regions=regions,
                    seconds=round(time.monotonic() - start, 3),
                    torch=torch.__version__,
                    transformers=tr.__version__,
                )
                metadata = file.with_suffix(".json")
                tmp.write_text(json.dumps(rec, sort_keys=True))
                tmp.replace(metadata)
                print(plate.root.name, task, rec["seconds"], flush=True)
        finally:
            del apply
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def parse_sources(kind, names, base=Path(".")):
    """Resolve sources locally by a controller pin or the camera's own receipt."""
    items, modes = [], {}
    for specification in names:
        token, _, requested = specification.partition(":")
        k, _, expected = token.partition("@")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,49}", k) or k in modes:
            raise ValueError(k)
        mode = requested or kind
        if mode not in ("whole", "portrait", "quick", "motion"):
            raise ValueError(mode)
        root = base / k
        pin = root / "digest"
        if pin.exists():
            if expected and expected != pin.read_text():
                raise ValueError("Different receipt")
            expected = pin.read_text()
        if sha(root / "image.png") != expected:
            raise ValueError("Invalid source")
        modes[k] = mode
        items.append(Plate(root, None, expected))
    if not items:
        raise ValueError("Expected at least one source")
    return modes, items


def capture(kind, names):
    import torch
    from worker import SERVER
    import requests

    modes, items = parse_sources(kind, names)
    if not torch.cuda.is_available():
        raise RuntimeError("No accelerator")
    pending_jobs = requests.get(SERVER + "/queue", timeout=10).json()
    if pending_jobs["queue_running"] or pending_jobs["queue_pending"]:
        raise RuntimeError("Finish the image batch before loading sensors")
    requests.post(
        SERVER + "/free", json={"unload_models": True, "free_memory": True}, timeout=20
    ).raise_for_status()
    measure(modes, items)


# Install this file as thrum_capture/__init__.py alongside h3-turn-models.json.
VIEWS = (
    "front",
    "left45",
    "left",
    "left135",
    "rear",
    "right135",
    "right",
    "right45",
    "high",
    "low",
)
REFERENCES = ("body", "portrait", "profile")


def commit(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Different content at {path}")
        return
    with path.open("xb") as f:
        f.write(data)


def archive(image, view, output, prompt):
    """Canonical pixels are exactly the ones saved for review and offline replay."""
    import torch

    if view not in VIEWS + REFERENCES:
        raise ValueError("Unknown camera")
    if (
        image.ndim != 4
        or image.shape[0] != 1
        or image.shape[-1] != 3
        or not image.is_floating_point()
    ):
        raise ValueError("Expected one HWC RGB camera, never a latent or batch")
    _, h, w, _ = image.shape
    if view in VIEWS and (w * 3 != h * 2 or min(h, w) < 64):
        raise ValueError("Full-body camera must be 2:3")
    x = image.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite pixels")
    # Match the stock SaveImage quantization once, before either branch.
    pixels = x[0].clamp(0, 1).mul(255).byte().contiguous()
    im = Image.fromarray(pixels.numpy())
    b = BytesIO()
    im.save(b, "PNG", compress_level=4)
    content = b.getvalue()
    fingerprint = hashlib.sha256(content).hexdigest()
    graph = json.dumps(prompt or {}, sort_keys=True, allow_nan=False).encode()
    graph_id = hashlib.sha256(graph).hexdigest()
    root = output / "thrum" / (view + "_" + fingerprint[:18] + "_" + graph_id[:10])
    root.mkdir(exist_ok=True, parents=True)
    commit(root / "image.png", content)
    commit(root / "graph.json", graph)
    note = dict(source=fingerprint, graph=graph_id, view=view, size=[w, h], version=1)
    commit(root / "capture.json", json.dumps(note, sort_keys=True).encode())
    return pixels.unsqueeze(0).float().div_(255), Plate(root, im, fingerprint)


class ThrumPlate:
    CATEGORY = "Thrum"
    RETURN_TYPES = ("IMAGE", "THRUM_PLATE")
    RETURN_NAMES = ("rgb", "camera")
    FUNCTION = "store"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",), "view": (list(VIEWS + REFERENCES),)},
            "hidden": {"prompt": "PROMPT"},
        }

    def store(self, image, view, prompt=None):
        import folder_paths

        out = Path(folder_paths.get_output_directory())
        rgb, plate = archive(image, view, out, prompt)
        result = {
            "filename": "image.png",
            "subfolder": (plate.root.relative_to(out)).as_posix(),
            "type": "output",
        }
        return {"ui": {"images": [result]}, "result": (rgb, plate)}


class ThrumFields:
    CATEGORY = "Thrum"
    RETURN_TYPES = ()
    FUNCTION = "store"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"front": ("THRUM_PLATE",)},
            "optional": {v: ("THRUM_PLATE",) for v in VIEWS[1:]},
        }

    def store(self, front, **others):
        import folder_paths
        import comfy.model_management as mm

        plates = {"front": front, **others}
        if len({p.digest for p in plates.values()}) != len(plates):
            raise ValueError("A repeated frame cannot serve as two cameras")
        for view, item in plates.items():
            if json.loads((item.root / "capture.json").read_bytes())["view"] != view:
                raise ValueError("Wrong camera")

        def load(task):
            return sensors(
                task, Path(folder_paths.models_dir) / "sapiens2", mm.get_torch_device()
            )

        def release():
            mm.unload_all_models()
            mm.soft_empty_cache()

        measure("whole", list(plates.values()), load, release)
        return ()


NODE_CLASS_MAPPINGS = {"ThrumPlate": ThrumPlate, "ThrumFields": ThrumFields}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ThrumPlate": "Thrum • Cache camera",
    "ThrumFields": "Thrum • Pose, normals and point maps",
}


if __name__ == "__main__":
    if sys.argv[1:] == ["setup"]:
        setup()
    else:
        capture(sys.argv[1], sys.argv[2:])
