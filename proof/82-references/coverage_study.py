"""Measure opaque coverage and residual edge response across a full turn."""

import json
import cv2
import numpy as np
from texture import sheet, rgb
from measure import skin
from parts import pose
from garment import fields, changes


def windows(mask, warm, box):
    """Local projected visibility, fixed in fractions of figure height."""
    x, y, w, h = box
    u = np.abs(np.arange(mask.shape[1]) - x - w / 2) / h
    v = (np.arange(mask.shape[0]) - y) / h
    out = {}
    for label, lo, hi, top, bottom in [
        ("neckline", 0, 0.02, 0.23, 0.30),
        ("hipSides", 0.055, 0.111, 0.43, 0.535),
        ("waistband", 0, 0.08, 0.43, 0.49),
    ]:
        cols = (lo <= u) & (u < hi)
        rows = (top <= v) & (v < bottom)
        selected = mask & rows[:, None] & cols[None, :]
        out[label] = round(float(warm[selected].mean()), 4) if selected.any() else None
    return out


def report(name, role):
    row, code = sheet(name, role)
    detail = {}
    for angle, frame in row["frames"].items():
        mask = rgb(frame, "mask")[:, :, 0] > 128
        x, y, w, h = frame["box"]
        colour = rgb(frame)
        warm = skin(colour, mask)
        # Exclude arms. This fixed central strip includes chest and abdomen.
        u, v = np.indices(mask.shape, dtype="f")[::-1]
        mid = x + w * 0.5
        trunk = (np.abs(u - mid) < h * 0.075) & mask
        proportions = {}
        for label, lower, upper in [
            ("upper", 0.155, 0.345),
            ("waist", 0.345, 0.455),
            ("hip", 0.455, 0.565),
        ]:
            use = trunk & (v >= y + h * lower) & (v < y + h * upper)
            proportions[label] = (
                round(float(warm[use].mean()), 4) if use.any() else None
            )
        stats = dict(visible=frame["skin"], trunk=proportions)
        if angle in ("Front", "Rear"):
            stats["windows"] = windows(mask, warm, frame["box"])
        if "profile" in frame:
            stats.update(
                peak=frame["profile"]["peak"],
                projection=round(
                    float(frame["profile"]["prominence"] * row["inputs"]["height"]), 2
                ),
            )
        if "normal" in frame["images"]:
            # Vertical pairs across a chroma boundary. Ignore isolated background
            # noise and exclude the arm and hand wherever they are separable.
            gap = max(1, round(0.004 * h))
            inside = (
                cv2.erode(
                    (trunk & (v >= y + 0.16 * h) & (v < y + 0.56 * h)).astype("uint8"),
                    np.ones((7, 7), np.uint8),
                )
                > 0
            )
            both = inside[:-gap] & inside[gap:]
            edges = warm[:-gap] != warm[gap:]
            stats["boundaryPairs"] = int((both & edges).sum())
            for kind in ["normal", "depth"]:
                data, valid = fields(rgb(frame, kind), kind)
                jump = changes(data, kind, gap)
                ok = both & valid[:-gap] & valid[gap:]
                near = (
                    cv2.dilate(
                        edges.astype("uint8"), np.ones((gap * 6 + 1, 1), np.uint8)
                    )
                    > 0
                )

                def quantiles(use):
                    return (
                        np.percentile(jump[ok & use], [50, 90, 99]).round(3).tolist()
                        if (ok & use).any()
                        else None
                    )

                stats[kind] = dict(
                    iou=frame[kind + "IoU"],
                    boundary=quantiles(edges),
                    interior=quantiles(~near),
                    neckline=quantiles(
                        edges
                        & (np.abs(u[:-gap] - mid) < 0.02 * h)
                        & (v[:-gap] > y + 0.22 * h)
                        & (v[:-gap] < y + 0.30 * h)
                    )
                    if angle == "Front"
                    else None,
                )
        detail[angle] = stats
    return dict(
        key=code,
        meanVisible=round(float(np.mean([m["visible"] for m in detail.values()])), 5),
        armDegrees=pose(row["frames"]["Front"]),
        views=detail,
    )


if __name__ == "__main__":
    import sys

    print(json.dumps({s: report("orla", s) for s in sys.argv[1:]}, indent=2))
