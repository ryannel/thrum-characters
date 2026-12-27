"""Measure dark apertures on red brick or timber from a 2x2 orthographic sheet."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from ..receipts import atomic_write_json, sha256_file

SIDES = ("front", "right", "rear", "left")


def measure(tile, span, style="brick"):
    h, w = tile.shape[:2]
    b, g, r = cv2.split(tile.astype(np.int16))
    brick = (r - b > 42) & (r > g + 15)
    cols = np.where(brick.sum(axis=0) > 0.14 * h)[0]
    rows = np.where(brick.sum(axis=1) > 0.22 * w)[0]
    if not len(cols) or not len(rows):
        raise ValueError("No warm masonry envelope")
    x0, x1, base = int(cols[0]), int(cols[-1] + 1), int(rows[-1] + 1)
    if style == "timber":
        # White corner boards and concrete strip are outside the red siding mask.
        body = r + g + b < 700
        edge = np.where(body[base - int(h * 0.15) : base - 5].mean(axis=0) > 0.8)[0]
        edge = edge[(edge > x0 - 0.06 * w) & (edge < x1 + 0.06 * w)]
        if len(edge):
            x0, x1 = int(edge[0]), int(edge[-1] + 1)
        base = int(np.where(body[:, x0:x1].mean(axis=1) > 0.75)[0][-1] + 1)
    scale = span / (x1 - x0)
    mask = ((r + g + b < 360) & (r - b < 25)).astype(np.uint8)
    size = max(3, round(0.07 / scale) | 1)
    if style == "timber":
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    openings = []
    for x, y, width, height, area in stats[1:].tolist():
        if not (
            x0 < x < x + width < x1
            and 0.4 < width * scale < 3
            and 0.4 < height * scale < 5
            and area > 0.65 * width * height
        ):
            continue
        sill = (base - y - height) * scale
        kind = "door" if sill < 0.55 else "round" if height < 1.25 * width else "window"
        openings.append(
            dict(
                kind=kind,
                center=(x + 0.5 * width - 0.5 * (x0 + x1)) * scale,
                width=width * scale,
                sill=sill,
                height=height * scale,
                pixels=[x, y, width, height],
            )
        )
    return dict(
        bounds=[x0, x1, base],
        metres_per_pixel=scale,
        openings=sorted(openings, key=lambda a: a["center"]),
    )


def survey(path, width=7.0, depth=11.0, eaves=4.0, rise=2.0, style="brick"):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    h, w = np.array(image.shape[:2]) // 2
    source = {"sheet_sha256": sha256_file(path), "tiles": {}}
    design = dict(width=width, depth=depth, eaves=eaves, rise=rise, walls={})
    if style != "brick":
        design["style"] = style
    for i, side in enumerate(SIDES):
        y, x = i // 2 * h, i % 2 * w
        tile = image[y : y + h, x : x + w]
        record = measure(tile, depth if i % 2 else width, style)
        source["tiles"][side] = record
        design["walls"][side] = []
        for obj in record["openings"]:
            a = {
                k: round(v, 3) if isinstance(v, float) else v
                for k, v in obj.items()
                if k != "pixels"
            }
            if a["kind"] == "round":
                a["sill"] = round(a["sill"] + (a["height"] - a["width"]) / 2, 3)
                a["height"] = a["width"]
            design["walls"][side].append(a)
            u, v, dx, dy = obj["pixels"]
            cv2.rectangle(tile, (u, v), (u + dx, v + dy), (90, 240, 40), 4)
            cv2.putText(
                tile,
                f"{a['width']:.2f}m",
                (u - 12, v - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (5, 245, 245),
                2,
                cv2.LINE_AA,
            )
        lo, hi, base = record["bounds"]
        cv2.line(tile, (lo, base), (hi, base), (245, 165, 15), 4)
    return design, source, image


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sheet", type=Path)
    p.add_argument("output", type=Path)
    for name, value in dict(width=7, depth=11, eaves=4, rise=2).items():
        p.add_argument("--" + name, type=float, default=value)
    p.add_argument("--style", choices=("brick", "timber"), default="brick")
    args = vars(p.parse_args())
    out = args.pop("output")
    design, source, image = survey(args.pop("sheet"), **args)
    atomic_write_json(out / "measurements.json", source)
    atomic_write_json(out / "design.json", design)
    if not cv2.imwrite(str(out / "survey.png"), image):
        raise OSError("Could not save overlay")
