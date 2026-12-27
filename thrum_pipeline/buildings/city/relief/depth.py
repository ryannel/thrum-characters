"""Optional local relative-depth evidence, with a pinned checkpoint and reusable cache."""

import argparse
from io import BytesIO
from pathlib import Path
import os
from time import perf_counter
import cv2
import numpy as np
from ....receipts import (
    atomic_write_json,
    atomic_write_bytes,
    sha256_file,
    sha256_bytes,
)
from ..addresses import read

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
HASHES = {
    "config.json": "c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75",
    "model.safetensors": "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
    "preprocessor_config.json": "d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84",
}


def load_weights(folder, fetch=False):
    for name, digest in HASHES.items():
        p = folder / name
        if not p.is_file() and fetch:
            if os.environ.get("THRUM_OFFLINE", "1") != "0":
                raise ValueError("Set THRUM_OFFLINE=0 to fetch model files")
            from urllib.request import urlopen

            with urlopen(
                f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", timeout=120
            ) as stream:
                raw = stream.read(100 * 1024 * 1024)
            if sha256_bytes(raw) != digest:
                raise ValueError("Unexpected download")
            folder.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(p, raw)
        if not p.is_file() or sha256_file(p) != digest:
            raise ValueError(f"Missing or modified model file {p}")


def run(folder, images, fetch=False, short=420):
    load_weights(folder, fetch)
    if not 196 <= short <= 728:
        raise ValueError("Choose a short edge in 196–728")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from PIL import Image, ImageOps
    import torch
    import transformers

    torch.set_num_threads(5)
    net = None
    for image in images:
        key = dict(
            image=sha256_file(image),
            short=short,
            code=sha256_file(Path(__file__)),
            model=MODEL,
            revision=REVISION,
            hashes=HASHES,
            transformers=transformers.__version__,
            torch=str(torch.__version__),
            kind="relative inverse depth, higher is closer",
        )
        slug = sha256_bytes(str(sorted(key.items())).encode())[:16]
        base = image.parent / ("depth-" + slug)
        index = base / "source.json"
        path = base / "relative.npy"
        if index.is_file():
            data = read(index)
            if data["key"] != key or data["depth_sha256"] != sha256_file(path):
                raise ValueError("Modified depth cache")
            print("replay", base)
            continue
        if net is None:
            net = transformers.AutoModelForDepthEstimation.from_pretrained(
                folder, local_files_only=True, use_safetensors=True
            ).eval()
            prep = transformers.AutoImageProcessor.from_pretrained(
                folder, local_files_only=True
            )
        started = perf_counter()
        rgb = ImageOps.exif_transpose(Image.open(image)).convert("RGB")
        w, h = rgb.size
        scale = min(short / min(w, h), 1302 / max(w, h))
        height, width = [max(56, 14 * round(a * scale / 14)) for a in (h, w)]
        inputs = prep(
            images=rgb,
            size=dict(height=height, width=width),
            keep_aspect_ratio=False,
            return_tensors="pt",
        )
        with torch.inference_mode():
            field = net(**inputs).predicted_depth
            arr = torch.nn.functional.interpolate(
                field[:, None], size=(h, w), mode="bicubic", align_corners=False
            )[0, 0].numpy()
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite depth")
        base.mkdir(parents=True, exist_ok=True)
        raw = BytesIO()
        np.save(raw, arr, allow_pickle=False)
        atomic_write_bytes(path, raw.getvalue())
        dt = perf_counter() - started
        lo, hi = np.percentile(arr, [1, 99])
        cv2.imwrite(
            str(base / "depth.png"),
            np.uint16(np.clip((arr - lo) / max(1e-6, hi - lo), 0, 1) * 65535),
        )
        record = dict(
            key=key,
            seconds=round(dt, 4),
            network_size=[width, height],
            source_size=[w, h],
            depth_sha256=sha256_file(path),
            percentiles_1_99=[float(lo), float(hi)],
        )
        atomic_write_json(index, record)
        print(image, base, round(dt, 3), width, height, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("images", nargs="*", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--short", type=int, default=420)
    run(**vars(cli.parse_args()))
