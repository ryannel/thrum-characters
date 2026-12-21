"""Measure field changes across opaque colour edges on the actual registered grid."""

import argparse
import json
import cv2
import numpy as np
from bank import BANK, REVIEW, updating, image
from reference_views import decode, load
from sets import reviewed, DEVELOPMENT, TEST
from sculpt.store import Cache, encode


# Window in fractions of the figure height. Exclude the arm and silhouette.
# Enter and leave mean the first pixel below a transition, scanning down.
BANDS = {
    "Neckline": (0.17, 0.36, 0.06, True),
    "Lower edge": (0.17, 0.36, 0.06, False),
    "Waistband": (0.38, 0.56, 0.07, True),
    "Leg opening": (0.38, 0.56, 0.07, False),
}
VIEWS = ("Front", "Rear")
OFFSETS = (-2, -1, 0, 1, 2)


def changes(data, gap):
    """Compare vertical pairs. Unsupported intervals stay missing."""
    n = data["normal"]
    z = data["depth"]
    if gap < 1 or gap >= len(z):
        raise ValueError("Invalid edge span")
    a = gap // 2
    b = gap - a
    good = cv2.erode(
        data["valid"].astype("uint8"),
        np.ones((gap + 1, 1), "uint8"),
        anchor=(0, a),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    bend = np.full(z.shape, np.nan, "f")
    dot = (n[:-gap] * n[gap:]).sum(-1)
    bend[a:-b] = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    bend[~good] = np.nan
    step = np.full_like(bend, np.nan)
    step[a:-b] = np.abs(z[:-gap] - z[gap:]) * 1000
    step[~good] = np.nan
    return bend, step


def quantile(values, q=50):
    return round(float(np.percentile(values, q)), 3)


def profile(matrix):
    adjacent = (matrix[0] + matrix[-1]) * 0.5
    excess = matrix[2] - adjacent
    return dict(
        sweep=[quantile(row) for row in matrix],
        edge=quantile(matrix[2]),
        adjacent=quantile(adjacent),
        p90=quantile(matrix[2], 90),
        excess=quantile(excess),
        p90Excess=quantile(excess, 90),
    )


def strongest(x, y, excess):
    """Choose one example using the largest median excess over 11 consecutive columns."""
    centres = []
    for i in range(5, len(x) - 5):
        region = slice(i - 5, i + 6)
        if x[i + 5] - x[i - 5] == 10 and np.max(np.abs(np.diff(y[region]))) <= 4:
            centres.append((float(np.median(excess[region])), i))
    if not centres:
        return None
    peak, i = max(centres)
    return dict(pixel=[int(x[i]), int(y[i])], medianExcess=round(peak, 3))


def band(data, box, gap, bend, step, spec):
    lo, hi, width, entering = spec
    bx, by, bw, bh = box
    blue = data["blueCoverage"]
    y, x = np.where((blue[1:] != blue[:-1]) & (blue[1:] == entering))
    y += 1
    inside = (
        (np.abs(x - bx - bw / 2) < bh * width)
        & (y >= by + lo * bh)
        & (y < by + hi * bh)
    )
    # Only retain a single stable crossing per image column, with control
    # spans entirely outside that crossing. Do not select on field strength.
    pad = 2 * gap + (gap + 1) // 2
    keep = inside & (y >= pad) & (y + pad < len(blue))
    x, y = x[keep], y[keep]
    counts = np.bincount(x, minlength=blue.shape[1])
    safe = cv2.erode(
        data["valid"].astype("uint8"),
        np.ones((7, 7), "uint8"),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    offsets = np.arange(-pad, pad + 1)[:, None]
    line = blue[y + offsets, x]
    stable = np.all(line == ((offsets >= 0) == entering), axis=0)
    good = (counts[x] == 1) & stable & np.all(safe[y + offsets, x] > 0, axis=0)
    count = int(good.sum())
    if not count:
        return dict(candidates=int(inside.sum()), columns=0)
    order = np.argsort(x[good])
    x, y = x[good][order], y[good][order]
    endpoints = y + np.array([-(gap // 2), gap - gap // 2])[:, None]
    if not data["lowConfidence"][endpoints, x].all():
        raise ValueError("An opaque edge entered the high-confidence measurements")
    rows = y + gap * np.array(OFFSETS)[:, None]
    angles, jumps = bend[rows, x], step[rows, x]
    if not (np.isfinite(angles).all() and np.isfinite(jumps).all()):
        raise ValueError("Missing range or direction in usable interval")
    return dict(
        candidates=int(inside.sum()),
        columns=count,
        degrees=profile(angles),
        nominalMm=profile(jumps),
        example=strongest(x, y, angles[2] - (angles[0] + angles[-1]) * 0.5),
    )


def paint(values):
    scale = [0, 5, 15, 30, 45]
    stops = [
        [24, 44, 55],
        [51, 176, 163],
        [255, 205, 126],
        [248, 98, 96],
        [255, 235, 239],
    ]
    picture = np.stack(
        [np.interp(values, scale, c) for c in zip(*stops, strict=True)], -1
    )
    return np.nan_to_num(picture).round().astype("uint8")


def inspect(data, box):
    gap = max(1, round(box[3] * 0.004))
    bend, step = changes(data, gap)
    return dict(
        gap=gap,
        bands={k: band(data, box, gap, bend, step, spec) for k, spec in BANDS.items()},
    ), paint(bend)


def study(name):
    stamp = reviewed()[name]["report"]
    report = load(stamp)
    ref = report["keys"][report["roles"][2]]
    row = load(ref)
    if row["name"] != name or row["kind"] != "body" or report["name"] != name:
        raise ValueError("Wrong set")
    cache = Cache(BANK, False)
    metrics = {}
    frames = {}
    for angle in VIEWS:
        f = row["frames"][angle]
        measurement, picture = inspect(decode(row, angle), f["box"])
        f["images"]["bend"] = image(cache, picture)
        metrics[angle] = measurement
        frames[angle] = f
    role = "mask-edges"
    row.update(
        role=role, views=VIEWS, frames=frames, edges=metrics, report=stamp, source=ref
    )
    code = cache.blob(encode(row), "json").split(".")[0]
    with updating(REVIEW / "catalog.json") as index:
        if load(index[name]["contour"]["review"])["report"] != stamp:
            raise ValueError("Selected set changed")
        index[name][role] = dict(
            key=code,
            kind="body",
            title="Colour edges · slopes",
            views=list(VIEWS),
            report=stamp,
        )
    return dict(
        key=code, report=stamp, field=ref, normals=report["bodyNormal"], views=metrics
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="+", choices=DEVELOPMENT + TEST)
    print(
        json.dumps(
            {n: study(n) for n in cli.parse_args().names}, indent=2, allow_nan=False
        )
    )
