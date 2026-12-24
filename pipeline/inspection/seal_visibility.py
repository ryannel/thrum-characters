"""Optical closure of the mouth from first-hit surface labels.

Projected areas are in mm² on the inspection plane. A tiny connected sliver
is reported even where a whole-mouth Dice score would round to 1. This test
does not establish contact, thickness or freedom from self-intersections.
"""

import numpy as np
import cv2


PARTS = {"upper": 5, "lower": 6, "tongue": 7, "gum": 8}


def extent(mask, step):
    y, x = np.nonzero(mask)
    if not len(x):
        return dict(samples=0, area=0.0, span=0.0, peak=0.0, largest=0.0, box=None)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("B"), connectivity=8)
    # A row higher up in a column is not part of a lower disconnected gap.
    guard = np.pad(mask, ((1, 1), (0, 0))).astype("b")
    diff = np.diff(guard, axis=0).T
    thick = (np.where(diff == -1)[1] - np.where(diff == 1)[1]).max()
    return dict(
        samples=len(x),
        area=round(len(x) * step**2, 6),
        span=round(float((1 + x.max() - x.min()) * step), 5),
        peak=round(float(thick * step), 5),
        largest=round(float(stats[1:, cv2.CC_STAT_AREA].max() * step**2), 6),
        box=[int(x.min()), int(y.min()), int(x.max()), int(y.max())],
    )


def measure(part, step, lining=None):
    """IDs 0–4 are background, skin and eye surfaces. 5–8 are oral objects.
    Optional lining is a skin annotation and never vetoes the seal by itself.
    """
    p = np.asarray(part)
    if (
        p.ndim != 2
        or min(p.shape) < 8
        or p.dtype.kind not in "ui"
        or p.min() < 0
        or p.max() > 8
        or not np.isfinite(step)
        or step <= 0
    ):
        raise ValueError("Check screen and resolution")
    h, w = p.shape
    if not (p[h // 4 : h - h // 4, w // 4 : w - w // 4] == 1).any():
        raise ValueError("No visible skin near the test site")
    seen = p >= 5
    if np.any(seen[[0, -1]]) or np.any(seen[:, [0, -1]]):
        raise ValueError("Crop cuts a visible oral part")
    metrics = {name: extent(p == v, step) for name, v in PARTS.items()}
    metrics["oral"] = extent(seen, step)
    metrics["enamel"] = extent((p == 5) | (p == 6), step)
    if lining is not None:
        if lining.shape != p.shape or lining.dtype != bool or np.any(lining & (p != 1)):
            raise ValueError("Bad lining label")
        metrics["lining"] = extent(lining, step)
    return dict(
        state="visible" if seen.any() else "occluded", step=float(step), areas=metrics
    )
