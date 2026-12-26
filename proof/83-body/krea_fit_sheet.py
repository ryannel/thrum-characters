"""Screen the saved studio sheets for duplicated figures, cropping and unequal scale."""

import argparse
import json

import cv2
import numpy as np
from PIL import Image

from krea_fit import ROOT, digest, read, encode, exact


def boxes(rgb, threshold):
    """Approximate body boxes on the light, neutral studio sweep only."""
    h, w = rgb.shape[:2]
    if w <= h or rgb.shape != (h, w, 3):
        raise ValueError("Check sheet")
    a = rgb.astype(np.int16)
    chosen = (np.ptp(a, axis=2) > threshold) | (np.max(a, axis=2) < 118)
    joined = cv2.morphologyEx(
        chosen.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    return sorted(
        [int(x), int(y), int(dx), int(dy)]
        for x, y, dx, dy, area in stats[1:]
        if dy > h * 0.55 and area > h * w * 0.013
    )


def screen(a):
    views = [boxes(a, threshold) for threshold in (19, 23, 27)]
    counts = [len(v) for v in views]
    out = dict(counts=counts, boxes=views[1])
    if counts != [4, 4, 4]:
        return out
    h, w = a.shape[:2]
    x, y, dx, dy = np.array(views[1]).T
    out.update(
        heightSpan=int(np.ptp(dy)),
        nearestEdge=int(np.min([x, y, w - x - dx, h - y - dy])),
        maxCenterOffset=round(
            float(np.max(abs(x + dx / 2 - w * (np.arange(4) + 0.5) / 4))), 2
        ),
    )
    return out


def teal_panels(a):
    """A second count for the teal outfit when coloured floors join the feet."""
    h, w = a.shape[:2]
    if w <= h or a.shape != (h, w, 3):
        raise ValueError("Check sheet")
    s = a[round(0.19 * h) : round(0.66 * h)].astype(np.int16)
    diff = np.minimum(s[:, :, 1], s[:, :, 2]) - s[:, :, 0]
    counts = []
    for t in (9, 12, 16):
        bars = (diff > t).mean(0) > 0.075
        spans = np.flatnonzero(np.diff(np.r_[False, bars, False])).reshape(-1, 2)
        runs = [(int(i), int(j)) for i, j in spans if j - i > 0.03 * w]
        counts.append(len(runs))
        if t == 12:
            centers = [(i + j) / 2 for i, j in runs]
    return dict(counts=counts, centers=centers)


def profile(a):
    """Measure the garment edges in the second view of a visually checked Y3 layout."""
    if a.shape != (768, 1344, 3) or teal_panels(a)["counts"] != [4, 4, 4]:
        raise ValueError("Check four figures and framing")
    rgb = a[:, 360:636].astype(np.int16)
    diff = np.minimum(rgb[:, :, 1], rgb[:, :, 2]) - rgb[:, :, 0]
    answer = {}
    for k in (9, 12, 16):
        mask = diff >= k
        left = 360 + np.argmax(mask, axis=1)
        right = 635 - np.argmax(mask[:, ::-1], axis=1)
        valid = mask.sum(1) > 25

        def edge(values, i, j, quantile):
            samples = values[i:j][valid[i:j]]
            if len(samples) < (j - i) // 2:
                raise ValueError("Check obstruction in side profile")
            return int(round(np.percentile(samples, quantile)))

        answer[str(k)] = dict(
            topEdgeX=edge(right, 210, 280, 95),
            shortsRearX=edge(left, 355, 447, 5),
            shortsFrontX=edge(right, 337, 376, 80),
        )
    return answer


def check(n, teal=False, side=False):
    p = ROOT / (n + ".png")
    r = read(p.with_suffix(".metrics"))
    if digest(p) != r["photo"] or r["view"] != "sheet":
        raise ValueError("Check original sheet")
    with Image.open(p) as im:
        measure = profile if side else teal_panels if teal else screen
        return dict(sha256=r["photo"], **measure(np.asarray(im.convert("RGB"))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="+")
    cli.add_argument("--save", action="store_true")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--teal", action="store_true")
    group.add_argument("--side", action="store_true")
    args = cli.parse_args()
    for name in args.names:
        row = check(name, args.teal, args.side)
        if args.save:
            extension = (
                ".profile" if args.side else ".panels" if args.teal else ".sheet"
            )
            exact(ROOT / (name + extension), encode(row), True)
        print(
            name,
            json.dumps({k: v for k, v in row.items() if k not in ("sha256", "boxes")}),
        )
