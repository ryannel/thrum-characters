"""Fetch the pinned public refiner on the GPU. No subject inputs are required for setup."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tarfile

REVISION = "7f1dd80eed4a6d856d89cdce735feb66890aa5de"
SOURCE = "efe4725bd250bf7f6b151b8c514e8c90be597175e9de697bf2470464725009bb"
HF = "https://huggingface.co/"
LOCK = {
    "source.tar.gz": ("https://codeload.github.com/Dreamaker-MrC/Any-Resolution-Any-Geometry/tar.gz/" + REVISION, SOURCE),
    "ckpt_promask_best.pth": (HF + "Kingslanding/Any-Resolution-Any-Geometry/resolve/2ca0af639e5988db2b9e9f3ee06403ef771554e2/ckpt_promask_best.pth",
                             "e9eb16706902456e4eec8175c2a500d1cc0a33a646c3ecf427e7eea11a7db80e"),
    "depth_anything_v2_vits.pth": (HF + "depth-anything/Depth-Anything-V2-Small/resolve/03876f8651c73a60fe4c2c48294e09fcb6838fcf/depth_anything_v2_vits.pth",
                                  "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"),
    "metric_depth_vit_small_800k.pth": (HF + "JUGGHM/Metric3D/resolve/80d2d1410afb4b23cd9d18c6be9144483d4b70b6/metric_depth_vit_small_800k.pth",
                                      "b34b2a2be9148054991cef7e417930e1320602ba7bc503b0ee4e7888543728f6"),
}
HERE = Path(__file__).resolve().parent
PIP = ["numpy==1.26.4", "opencv-python-headless==4.10.0.84", "matplotlib==3.10.0",
       "pillow==10.4.0", "einops==0.8.1", "mmengine==0.10.7", "timm==1.0.17", "huggingface_hub==0.34.3"]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
    url, want = LOCK[name]
    dest = Path(name)
    if not dest.exists():
        part = Path(name + ".part")
        sp.run(["curl", "-fsSL", "--proto", "=https", "--max-time", "960", "--connect-timeout", "30",
                "-o", str(part), url], check=True)
        if sha(part) != want:
            raise ValueError("Check upstream " + name)
        part.rename(dest)
    elif sha(dest) != want:
        raise ValueError("Bad checkpoint " + name)
    print("Verified", name, flush=True)


def replace(path, before, after):
    src = Path(path).read_text()
    if src.count(before) != 1:
        raise ValueError("Check revision " + path)
    Path(path).write_text(src.replace(before, after))


def prepare(archive):
    if sha(archive) != SOURCE:
        raise ValueError("Unexpected archive")
    with tarfile.open(archive, "r:gz") as src:
        for entry in src:
            name = Path(entry.name)
            if not entry.isfile() or name.suffix != ".py" or name.is_absolute() or ".." in name.parts:
                continue
            path = Path(*name.parts[1:])
            if not (str(path).startswith("src/") or str(path) == "tools/infer.py"):
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as target:
                shutil.copyfileobj(src.extractfile(entry), target)
    # Force tensor-only loading. Match the exact weights. Do not retain unused VGGT
    # intermediates. Both dense heads index only four of the original 24 blocks.
    model = "src/models/URGT.py"
    replace(model, "torch.load(self.pretrained_model_path, weights_only=False)",
            "torch.load(self.pretrained_model_path, map_location='cpu', mmap=True, weights_only=True)")
    agg = "src/external/vggt/models/aggregator_joint.py"
    replace(agg, "output_list.append(concat_inter)",
            "output_list.append(concat_inter if len(output_list) in (4,11,17,23) else None)")
    # Default remains a square grid. For the portrait trial tell the existing
    # global position helper the real number of rows and columns.
    replace(agg, "num_patch = int(S ** 0.5)",
            "rows, cols = getattr(self, 'portrait_grid', (int(S ** 0.5),)*2)\n        assert S == rows*cols")
    replace(agg, "num_mini_patch_h * num_patch, num_mini_patch_w * num_patch",
            "num_mini_patch_h * rows, num_mini_patch_w * cols")
    replace(agg, "global_pos, num_patch, num_patch,", "global_pos, rows, cols,")
    replace(model, "imgs_crop = []\n            bboxs = []\n            for h_start in h_splits:",
            "if hasattr(self, 'portrait_starts'):\n                h_splits, w_splits = self.portrait_starts\n"
            "            imgs_crop = []\n            bboxs = []\n            for h_start in h_splits:")
    return {p:sha(p) for p in (model, agg, "tools/infer.py")}


def setup():
    if HERE != Path("/root/orla") or Path.cwd() != HERE or os.environ.get("THRUM_OFFLINE"):
        raise ValueError("Use the designated online worker")
    with ThreadPoolExecutor(4) as pool:
        tasks = [pool.submit(fetch,k) for k in LOCK]
        sp.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check", "-q",
                *PIP], check=True)
        for task in tasks:
            task.result()
    files = prepare(Path("source.tar.gz"))
    with open("versions.txt", "w") as f:
        sp.run([sys.executable, "-m", "pip", "list", "--format=freeze"], stdout=f, check=True)
    import torch
    import torchvision
    from tools.infer import URGTModel
    from hubconf import metric3d_vit_small
    if not torch.cuda.is_available():
        raise ValueError("No GPU")
    print(torch.cuda.get_device_name(), torch.__version__, torchvision.__version__)
    Path("setup.json").write_text(json.dumps(dict(revision=REVISION, files=files, locks=LOCK, versions=sha("versions.txt"))))
    print("READY", flush=True)


if __name__ == "__main__":
    setup()
