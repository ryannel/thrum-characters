"""Private, restartable shape prior. Use only explicitly chosen development views."""

from pathlib import Path
import argparse
import os
import sys
import subprocess
import time
import hashlib
import json
from PIL import Image
import numpy as np
from subject98 import SUBJECT

HERE = Path(__file__).resolve().parent
PORT = HERE.parent / "91-ovoxel"
CACHE = SUBJECT.home
LOWER = {"lower": "front", "lowerBack": "rear", "lowerTurn": "left45"}
PARTS = ("body", "head", *LOWER)
STAGES = ("prepare", "cond", "coarse", "latent", "mesh")
SEED = 842


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(front, out, kind):
    from target import RAW, read, verify, read_fields

    view = LOWER.get(kind, "front")
    row = read(CACHE / "lock.json")["frames"][view]
    verify(row)
    data = read_fields(view)
    mask = data["mask"]
    pose = data["pose"]
    with Image.open(RAW / row["job"] / "image.png") as original:
        source = original.convert("RGB")
    if kind in LOWER:
        import cv2

        # Clip above the two knees, retain only the connected pieces that
        # contain a knee and keep context down to the toes.
        knees = pose[11:13, :2]
        hips = pose[9:11, :2]
        if min(pose[9:13, 2]) < 0.55:
            raise ValueError("Check body landmarks")
        top = round(np.mean(0.57 * knees[:, 1] + 0.43 * hips[:, 1]))
        mask = mask.copy()
        mask[:top] = False
        _, reg = cv2.connectedComponents(mask.astype("u1"))
        x, y = np.rint(knees).astype(int).T
        active = reg[y, x]
        if not active.all():
            raise ValueError("Knee off the visible surface")
        mask = np.isin(reg, active)
        if np.any(mask & data["coverage"]):
            raise ValueError("Lower limb crop overlaps coverage")
    return pack(source, mask, pose, row["source"]["image.png"], view, kind, out)


def pack(source, mask, pose, fingerprint, view, kind, out):
    if kind == "head":
        eye = pose[1:3, :2].mean(0)
        size = int(round(4.85 * np.linalg.norm(pose[1, :2] - pose[2, :2])))
        x0, y0 = np.rint(eye - [size * 0.5, size * 0.41]).astype(int)
        box = x0, y0, x0 + size, y0 + size
    else:
        yy, xx = np.where(mask)
        cx, cy = (xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2
        half = int(np.ceil(max(np.ptp(xx), np.ptp(yy)) * 0.514))
        box = round(cx) - half, round(cy) - half, round(cx) + half, round(cy) + half
    alpha = Image.fromarray(mask.astype("u1") * 255)
    scale = np.array(source.size * 2) / np.array(alpha.size * 2)
    crop = source.crop(tuple(np.rint(scale * box).astype(int)))
    crop.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    black = Image.new("RGB", crop.size)
    black.paste(crop, mask=alpha.crop(box).resize(crop.size, Image.Resampling.BILINEAR))
    black.save(out, format="PNG")
    return dict(
        crop=list(map(int, box)),
        resolution=list(black.size),
        image=fingerprint,
        view=view,
    )


def stage(args, root=CACHE, receipt=None, init=prepare):
    device = "cpu" if args.stage in ("prepare", "mesh") else args.device
    i = STAGES.index(args.stage)
    worker = None
    for part in args.parts:
        folder = root / "solid" / (part + str(args.size))
        folder.mkdir(parents=True, exist_ok=True)
        trail = [
            receipt or root / "lock.json",
            folder / "input.png",
            *(folder / f"{k}{args.size}.safetensors" for k in STAGES[1:4]),
            folder / f"mesh{args.size}.npz",
        ]
        for j in range(i + 1):
            src, dest = trail[j : j + 2]
            meta = dest.with_suffix(".json")
            if j == i and not meta.exists():
                break
            info = json.loads(meta.read_text())
            if (
                info["input"] != sha(src)
                or info["output"] != sha(dest)
                or info["seed"] != SEED
                or info["stage"] != STAGES[j]
                or info["part"] != part
                or (j == i and info["device"] != device)
            ):
                raise ValueError(f"Stale {dest}")
        else:
            print("verified", dest, flush=True)
            continue
        now = time.monotonic()
        tmp = dest.with_suffix(".part")
        if i == 0:
            extra = init(src, tmp, part)
        else:
            sys.path.insert(0, str(PORT))
            from geometry import torch, install, stage as load_worker, SEED as seed

            assert seed == SEED
            if worker is None:
                install()
                worker = load_worker(args.stage, torch.device(device), args.size)
                print(
                    "loaded", args.stage, round(time.monotonic() - now, 2), flush=True
                )
            with torch.inference_mode():
                extra = worker(src, tmp)
            if device == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()
        tmp.replace(dest)
        record = dict(
            seed=SEED,
            part=part,
            stage=args.stage,
            size=args.size,
            input=sha(src),
            output=sha(dest),
            seconds=round(time.monotonic() - now, 3),
            device=device,
            **extra,
        )
        meta.write_text(json.dumps(record, indent=2) + "\n")
        print(args.stage, part, record["seconds"], extra, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=STAGES)
    cli.add_argument("--device", choices=("mps", "cpu"), default="mps")
    cli.add_argument("--size", type=int, choices=(512, 1024), default=512)
    cli.add_argument("parts", nargs="+", choices=PARTS)
    args = cli.parse_args()
    os.environ.update(THRUM_OFFLINE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.stage:
        stage(args)
    else:
        for st in STAGES:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__)),
                    *sys.argv[1:],
                    "--stage",
                    st,
                ],
                check=True,
            )
