"""An explicitly local SAM 2.1 feature reader. RGB arrays are the only inputs."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image
from .records import checksum, signature
import hashlib

REVISION = "ee5bba1d82bb8749febdf90f45e84b687142ba03"
BASE_URL = (
    "https://huggingface.co/facebook/sam2.1-hiera-small/resolve/" + REVISION + "/"
)
PINS = {
    "config.json": "97ff9f65b76d107acda4247885f0a5555d0048850ae3c5f97183df289aaecde9",
    "processor_config.json": "f8a68e865cfad115c1c2763f3d93eca7b1c622da06da2a9273eb437fb2389b6d",
    "preprocessor_config.json": "6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d",
    "model.safetensors": "0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60",
}


def verify(directory):
    for name, pin in PINS.items():
        f = directory / name
        if not f.is_file() or checksum(f) != pin:
            raise ValueError(
                f"Expected {name} at revision {REVISION}. Check the offline weights."
            )


def stamp(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB")
    return signature([list(rgb.shape), hashlib.sha256(rgb.tobytes()).hexdigest()])


class Sensor:
    def __init__(self, models):
        import torch
        import transformers as tr

        verify(models)
        self.processor = tr.Sam2Processor.from_pretrained(models, local_files_only=True)
        self.model, info = tr.Sam2Model.from_pretrained(
            models,
            local_files_only=True,
            use_safetensors=True,
            output_loading_info=True,
        )
        if info.get("missing_keys") or info.get("mismatched_keys"):
            raise ValueError("Incomplete image weights")
        self.model.eval().cpu()
        self.version = signature(
            [
                REVISION,
                PINS,
                torch.__version__,
                tr.__version__,
                checksum(Path(__file__)),
            ]
        )

    def features(self, rgb):
        import torch

        stamp(rgb)
        with torch.inference_mode():
            inp = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
            hi, mid, lo = self.model.get_image_embeddings(inp.pixel_values)
            if tuple(lo.shape) != (1, 256, 64, 64) or tuple(mid.shape) != (
                1,
                64,
                128,
                128,
            ):
                raise ValueError((lo.shape, mid.shape))
            return lo[0].cpu().numpy(), mid[0].cpu().numpy()

    def cached(self, path, rgb):
        fingerprint = signature([self.version, stamp(rgb)])
        if not path.exists():
            lo, mid = self.features(rgb)
            if not np.isfinite(lo).all() or not np.isfinite(mid).all():
                raise ValueError("Invalid features")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                np.savez(f, uid=fingerprint, lo=lo.astype("f2"), mid=mid.astype("f2"))
        with np.load(path, allow_pickle=False) as d:
            if str(d["uid"]) != fingerprint:
                raise ValueError("Feature mismatch. Use a new cache label.")
            return d["lo"].astype("f"), d["mid"].astype("f")
