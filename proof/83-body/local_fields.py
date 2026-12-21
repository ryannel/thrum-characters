"""Generate optional, *unregistered* monocular diagnostics. Do not use as ground truth."""

import argparse
import io
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

os.environ["THRUM_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import models
import photos
from photos import WORK, bank

SEED = 12345


def inference(kind, device):
    import torch

    folder = str(models.verified(kind))
    if kind == "depth":
        from transformers import DepthAnythingForDepthEstimation
        network = DepthAnythingForDepthEstimation.from_pretrained(
            folder, local_files_only=True, use_safetensors=True).to(device).eval()
        preprocess = bank.read(Path(folder) / "preprocessor_config.json")

        @torch.inference_mode()
        def predict(image, size):
            # Keep aspect and multiples of the patch stride.
            wh = tuple(max(14, round(size * d / max(image.size) / 14) * 14) for d in image.size)
            rgb = np.asarray(image.resize(wh, Image.Resampling.BICUBIC), np.float32) / 255.
            rgb -= np.array(preprocess["image_mean"], "f")
            rgb /= np.array(preprocess["image_std"], "f")
            inputs = torch.from_numpy(rgb.transpose(2, 0, 1).copy())[None].to(device)
            return network(pixel_values=inputs).predicted_depth[0].float().cpu().numpy()
    else:
        from diffusers import MarigoldNormalsPipeline
        pipeline = MarigoldNormalsPipeline.from_pretrained(
            folder, variant="fp16", local_files_only=True, use_safetensors=True,
            torch_dtype=torch.float16 if device == "mps" else torch.float32).to(device)
        pipeline.set_progress_bar_config(disable=True)

        @torch.inference_mode()
        def predict(image, size):
            result = pipeline(image, processing_resolution=size, match_input_resolution=False,
                              num_inference_steps=4, generator=torch.Generator().manual_seed(SEED))
            return result.prediction[0].astype("f")
    return predict


def record(kind, name, spec, size, device):
    info = dict(kind=kind, source=spec["sha256"], name=name, seed=SEED, pixels=size,
                weights=models.MODELS[kind]["revision"], device=device,
                implementation=bank.filehash(Path(__file__)))
    return WORK / "fields" / bank.digest(bank.encode(info)), info


def restore(folder, info):
    meta = bank.read(folder / "result.json")
    path = folder / "field.npy"
    if meta["request"] != info or meta["digest"] != bank.filehash(path):
        raise ValueError(f"Changed map or metadata in {folder}")
    return np.load(path, allow_pickle=False)


def run(records, kind, device, size):
    predict = None
    for name, spec in records.items():
        raw, req, _ = photos.check(spec["attempt"], spec["sha256"])
        path, info = record(kind, name, spec, size, device)
        if (path / "result.json").exists():
            restore(path, info)
            print(name, kind, "cached", path.name, flush=True)
            continue
        start = time.monotonic()
        if predict is None:
            predict = inference(kind, device)
        with Image.open(io.BytesIO(raw)) as im:
            field = predict(im.convert("RGB"), size)
        if not np.isfinite(field).all() or np.ptp(field) < .001:
            raise ValueError("Invalid prediction")
        buf = io.BytesIO()
        np.save(buf, field, allow_pickle=False)
        bank.atomic(path / "field.npy", buf.getvalue())
        meta = dict(request=info, digest=bank.digest(buf.getvalue()),
                    shape=field.shape, seconds=round(time.monotonic() - start, 3))
        bank.atomic(path / "result.json", bank.encode(meta))
        print(name, kind, field.shape, field.min(), field.max(), path.name, meta["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("field", choices=("normal", "depth"))
    cli.add_argument("names", nargs="+", choices=photos.LABEL)
    cli.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    cli.add_argument("--size", type=int, default=1008)
    cli.add_argument("--selection", type=Path, default=photos.PINNED)
    args = cli.parse_args()
    selection = bank.read(args.selection)
    run({k: selection[k] for k in args.names}, args.field, args.device, args.size)
