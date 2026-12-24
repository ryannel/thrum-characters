"""Measure torso projection in a front or strict side view with reference overlays."""

from calipers import measure
from cache100 import write, REVIEW
from sheet import board, save
from h3_colour import pigment
from PIL import Image
import numpy as np
import cv2
import argparse


def span(m, row, centre):
    runs = np.flatnonzero(np.diff(np.r_[False, m[row], False].astype(int))).reshape(
        -1, 2
    )
    if not len(runs):
        return 0, 0
    dist = np.maximum(0, np.maximum(centre - runs[:, 1], runs[:, 0] - centre))
    j = dist.argmin()
    if dist[j] > 12:
        return 0, 0
    return tuple(runs[j])


def envelopes(mask, p):
    y, x = np.nonzero(mask)
    height = int(np.ptp(y) + 1)
    sy = int(round(p[11:13, 1].mean()))
    hy = int(round(p[23:25, 1].mean()))
    if not 0.19 < (hy - sy) / height < 0.41:
        raise ValueError("Check body landmarks")
    hi = np.arange(max(0, sy), min(len(mask), round(hy + 0.13 * height)))
    mid = np.interp(hi, [sy, hy], [p[11:13, 0].mean(), p[23:25, 0].mean()])
    e = np.array([span(mask, row, col) for row, col in zip(hi, mid)])
    return hi, e, (hi - sy) / (hy - sy), height


def gauge(key, side):
    rgb, mask, p = measure(key)
    if side == "left":
        p = p.copy()
        p[:, 0] = rgb.shape[1] - 1 - p[:, 0]
        rgb = rgb[:, ::-1].copy()
        mask = mask[:, ::-1].copy()
    y, edge, h, height = envelopes(mask, p)
    color = pigment(rgb) & mask
    edges = np.stack(
        (color[y].argmax(1), mask.shape[1] - color[y, ::-1].argmax(1)), axis=1
    )
    painted = color[y].any(1)
    # A garment edge can span behind the arm in a profile. Use the actual outside envelope there.
    sideview = side in ("left", "right")
    measured = {}
    canvas = rgb.copy()
    scale = 1710.0 / height
    values = []
    for name, lo, hi, q in [
        ("chest", 0.08, 0.46, 0.94),
        ("waist", 0.49, 0.72, 0.10),
        ("hips", 0.79, 1.13, 0.94),
    ]:
        valid = (h > lo) & (h < hi)
        blue = valid & painted
        lines = edge
        if not sideview and name != "waist" and blue.sum() > 6:
            lines = edges
            valid = blue
        spans = lines[:, 1] - lines[:, 0]
        valid &= (spans > 0.065 * height) & (spans < 0.4 * height)
        if valid.sum() < 6:
            raise ValueError("Inspect outline " + key)
        ids = np.where(valid)[0]
        choice = ids[np.argmin(abs(spans[ids] - np.quantile(spans[ids], q)))]
        a, b = lines[choice]
        r = int(y[choice])
        measured[name] = [int(a), r, int(b)]
        values.append(np.array([a, b]))
        cv2.line(canvas, (int(a), r), (int(b), r), (248, 183, 64), 3, cv2.LINE_AA)
        for u in (a, b):
            cv2.circle(canvas, (int(u), r), 5, (42, 106, 108), -1)
    a, b, c = values
    dims = {
        k: round((right - left) * scale, 1) for k, (left, _, right) in measured.items()
    }
    if sideview:
        dims.update(
            front_offset=round(float((a[1] - b[1]) * scale), 1),
            back_offset=round(float((b[0] - c[0]) * scale), 1),
        )
    return dict(
        pixels=measured, view=side, height=height, projected_mm=dims
    ), Image.fromarray(canvas)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label")
    cli.add_argument("side", choices=["front", "left", "right", "rear"])
    cli.add_argument("keys", nargs="+")
    a = cli.parse_args()
    readings = {}
    photos = []
    labels = []
    for k in a.keys:
        readings[k], picture = gauge(k, a.side)
        mm = readings[k]["projected_mm"]
        photos.append(picture)
        labels.append(
            k
            + "   "
            + " / ".join(str(round(mm[i])) for i in ("chest", "waist", "hips"))
        )
        print(k, mm, flush=True)
    save(
        board(
            [photos],
            [labels],
            "Projection at a common height     /     Approximate millimetres",
            660,
        ),
        a.label,
    )
    write(REVIEW / (a.label + ".json"), readings)
