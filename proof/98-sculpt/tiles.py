"""Private, local-only observation of overlapping camera crops. No networking."""

import argparse
import os
import time
import numpy as np
from PIL import Image, ImageOps
from target import HOME, FIT, RAW, read_fields, read, verify, digest, write
from local_models import files, PINS

BANK = HOME / "tiles"
CORE = ("collar", "waist", "elbow_l", "elbow_r", "knees", "calves", "upperlegs")
CROPS = (
    *CORE,
    "control",
    "patella_l",
    "patella_r",
    "shoulder_l",
    "shoulder_r",
    "leg",
    "lower",
    "bust",
)
WEIGHTS = ("normal", "pointmap")
FLIPS = ("raw", "flip")
INPUT = (1152, 1536)
SHAPE = (1024, 768)


def boxes(fields, size):
    p = fields["pose"][:, :2].astype(float)
    scale = np.array(size) / np.array(fields["mask"].shape[::-1])
    h = np.ptp(np.where(fields["mask"])[0]) * scale[1]
    if abs(scale[0] - scale[1]) > scale[0] * 0.005:
        raise ValueError("Wrong sensor aspect")
    p = (p + 0.5) * scale
    shoulders, hips, knees, feet = [p[i : i + 2].mean(0) for i in [5, 9, 11, 13]]

    def crop(center, height):
        wh = np.array([3, 4], dtype=int) * round(h * height / 4)
        tl = np.clip(np.round(center - wh / 2).astype(int), 0, np.array(size) - wh)
        return [int(n) for n in (*tl, *(tl + wh))]

    w, f = size
    return dict(
        control=[
            round(i) for i in (w / 2 - f * 0.18, f * 0.135, w / 2 + f * 0.18, f * 0.615)
        ],
        collar=crop(0.89 * shoulders + 0.11 * hips, 0.435),
        waist=crop(0.39 * shoulders + 0.61 * hips, 0.34),
        upperlegs=crop(0.52 * hips + 0.48 * knees, 0.405),
        knees=crop(knees, 0.335),
        calves=crop(0.46 * knees + 0.54 * feet, 0.355),
        leg=crop(0.68 * knees + 0.32 * feet, 0.524),
        lower=crop(0.47 * hips + 0.53 * feet, 0.65),
        bust=crop(0.59 * shoulders + 0.41 * hips, 0.603),
        **{
            prefix + "_" + side: crop(p[k + i], length)
            for prefix, k, length in [
                ("elbow", 7, 0.248),
                ("patella", 11, 0.215),
                ("shoulder", 5, 0.266),
            ]
            for i, side in enumerate(("l", "r"))
        },
    )


def make_frame(view, bank):
    row = bank["frames"][view]
    verify(row)
    path = RAW / row["job"] / "image.png"
    with Image.open(path) as original:
        boxes_by_part = boxes(read_fields(view, ["mask", "pose"]), original.size)
        return original.convert("RGB"), boxes_by_part


def item(bank, key, view, box, part, flip, precision="float16"):
    path = BANK / precision / key / view / (part + "_" + flip + ".npz")
    rec = dict(
        target=bank["fingerprint"],
        source=bank["frames"][view]["source"]["image.png"],
        model=PINS[key][2],
        view=view,
        crop=part,
        box=box,
        flip=flip,
        precision=precision,
        input=list(INPUT),
        revision=1,
    )
    return path, rec


def replay(path, expected):
    side = path.with_suffix(".json")
    if not side.exists() or not path.is_file():
        raise FileNotFoundError(path)
    saved = read(side)
    if saved["inputs"] != expected or digest(path) != saved["sha256"]:
        raise ValueError("Cached observation changed " + str(path))
    return saved


def network(key, device, precision):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch
    import transformers
    from transformers import (
        AutoImageProcessor,
        Sapiens2ForNormalEstimation,
        Sapiens2ForPointmapEstimation,
    )

    torch.manual_seed(145)
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(
            "Run locally on Metal, or specify --device cpu --precision float32"
        )
    path = files(key)
    api = dict(
        normal=Sapiens2ForNormalEstimation, pointmap=Sapiens2ForPointmapEstimation
    )[key]
    proc = AutoImageProcessor.from_pretrained(path, local_files_only=True)
    dtype = getattr(torch, precision)
    model = (
        api.from_pretrained(
            path, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
        )
        .eval()
        .to(device)
    )
    post = getattr(proc, "post_process_" + key + "_estimation")

    @torch.inference_mode()
    def apply(im, flip):
        data = proc(ImageOps.mirror(im) if flip == "flip" else im, return_tensors="pt")[
            "pixel_values"
        ].to(device=device, dtype=dtype)
        pred = model(pixel_values=data)
        outputs = post(pred, source_sizes=[im.size[::-1]], target_sizes=[SHAPE])[0]
        v = (
            outputs[{"normal": "normals", "pointmap": "pointmap"}[key]]
            .permute(1, 2, 0)
            .float()
            .cpu()
            .numpy()
        )
        if v.shape != (*SHAPE, 3) or not np.isfinite(v).all():
            raise ValueError("Invalid prediction")
        if flip == "flip":
            v = v[:, ::-1].copy()
            v[:, :, 0] *= -1
        return np.ascontiguousarray(v)

    return apply, dict(
        torch=str(torch.__version__),
        transformers=str(transformers.__version__),
        device=device,
    )


def observe(key, views, parts, flips, device, precision, run):
    start = time.monotonic()
    bank = read(HOME / "lock.json")
    apply = None
    n = 0
    for view in views:
        if view not in FIT:
            raise ValueError(view)
        original, regions = make_frame(view, bank)
        for part in parts:
            box = regions[part]
            for flip in flips:
                path, rec = item(bank, key, view, box, part, flip, precision)
                if path.exists() or path.with_suffix(".json").exists() or not run:
                    replay(path, rec)
                    continue
                if apply is None:
                    apply, env = network(key, device, precision)
                    print("Loaded", env, round(time.monotonic() - start, 2), flush=True)
                t = time.monotonic()
                im = original.crop(tuple(box)).resize(INPUT, Image.Resampling.LANCZOS)
                value = apply(im, flip)
                secs = time.monotonic() - t
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".part")
                with tmp.open("wb") as fd:
                    np.savez(fd, value=value)
                tmp.replace(path)
                write(
                    path.with_suffix(".json"),
                    dict(inputs=rec, sha256=digest(path), seconds=secs, env=env),
                )
                print(
                    view,
                    part,
                    flip,
                    round(secs, 2),
                    np.percentile(value[::8, ::8, 2], [5, 50, 95]).round(3),
                    flush=True,
                )
                n += 1
    print(
        key,
        n,
        "new",
        len(views) * len(parts) * len(flips) - n,
        "cached",
        round(time.monotonic() - start, 2),
        "s",
    )


def fields(bank, key, view, box, part, flip="raw", precision="float16"):
    path, rec = item(bank, key, view, box, part, flip, precision)
    replay(path, rec)
    with np.load(path, allow_pickle=False) as data:
        return data["value"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("key", choices=WEIGHTS)
    cli.add_argument("--views", nargs="+", default=FIT, choices=FIT)
    cli.add_argument("--parts", nargs="+", default=CORE, choices=CROPS)
    cli.add_argument("--flips", nargs="+", default=FLIPS, choices=FLIPS)
    cli.add_argument(
        "--precision", choices=["float16", "bfloat16", "float32"], default="float16"
    )
    cli.add_argument("--device", default="mps", choices=["mps", "cpu"])
    cli.add_argument(
        "--run",
        action="store_true",
        help="Infer missing crops locally. Otherwise replay only.",
    )
    observe(**vars(cli.parse_args()))
