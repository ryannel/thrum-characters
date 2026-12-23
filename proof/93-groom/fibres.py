"""Directional colour, coverage and transverse relief for a portable fallback."""

from rig import ROOT, unit
from base import ramp
import numpy as np
from PIL import Image
import cv2, json


def paint(style, out):
    cfg = json.loads((ROOT / "exports" / style / "hair/hair.json").read_text())
    rgb = np.array(cfg["color"], float)
    silver = cfg["recipe"]["silver"]
    if silver == "auto":
        silver = 0.0
    rng = np.random.default_rng(1284)
    h, w = 1536, 128
    t = np.linspace(0, 1, 112)
    strips = []
    for j in range(16):
        buf = np.zeros((h, w, 4), "B")
        buf[:, :, :3] = np.uint8(rgb * 0.98)
        count = round([54, 45, 36, 23, 19, 10, 7, 4][j // 2])
        for strand in range(count):
            x0 = rng.normal(0.5, 0.126)
            spin = rng.uniform(-0.064, 0.064)
            wiggle = np.sin(
                rng.uniform(0, 6.28) + np.pi * rng.uniform(0.8, 3.8) * t
            ) * rng.uniform(0.008, 0.045)
            x = x0 + spin * t + wiggle + rng.normal(0, 0.001, len(t))
            x = np.clip(x, 0.038, 0.962)
            y = (0.009 + 0.078 * rng.random() ** 3) + t * (
                0.9 - rng.random() ** 3 * 0.25
            )
            tone = rgb * rng.lognormal(0.12, 0.29)
            if rng.random() < silver:
                tone = np.array([188, 182, 170]) * rng.uniform(0.58, 1.14)
            cv2.polylines(
                buf,
                [np.int32(np.c_[x * w, y * h])],
                False,
                (*tone.clip(2, 240).tolist(), 255),
                int(rng.choice([1, 1, 1, 2])),
                cv2.LINE_AA,
            )
        length = np.linspace(0, 1, h)[:, None]
        buf[:, :, :3] = np.clip(
            buf[:, :, :3] * (0.72 + 0.35 * ramp(0, 0.33, length[..., None])), 0, 255
        )
        buf[:, :, 3] = buf[:, :, 3] * ramp(0, 0.058, length) * ramp(1, 0.77, length)
        strips.append(buf)
    tex = np.hstack(strips)
    Image.fromarray(tex).save(out / "fibre.png", compress_level=2)
    height = tex[:, :, 3].astype("f") / 255 * (0.55 + tex[:, :, :3].mean(2) / 192.0)
    slope = cv2.Sobel(
        cv2.GaussianBlur(height.astype("f"), (3, 3), 0.64), cv2.CV_32F, 1, 0, scale=0.24
    )
    n = unit(np.stack([-slope, np.zeros_like(slope), np.ones_like(slope)], -1))
    Image.fromarray(np.uint8(np.round(n * 127.5 + 127.5))).save(
        out / "grain.png", compress_level=2
    )
