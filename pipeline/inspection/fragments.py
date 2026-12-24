"""Audit what a largest-component silhouette would discard on a studio set.

Use a neutral surround test and a geometry prompt from two orientations. Return
all islands big enough to review, including suspects that are not body parts.
Do not use the signal to segment a costume or fill a missing surface.
"""

from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class Anomaly:
    state: str
    components: list
    mask: np.ndarray
    support: float
    reason: str


def outside(rgb, mask, normal):
    if (
        rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
        or rgb.shape[:2] != mask.shape
        or mask.dtype != bool
        or np.shape(normal) != (2, *rgb.shape)
        or not np.isfinite(normal).all()
        or not 0.02 < mask.mean() < 0.86
    ):
        raise ValueError("Check body, repeat readings and camera")
    h, w = mask.shape
    scale = h / 1024.0

    def disk(n):
        k = 2 * max(1, round(n * scale)) + 1
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    y, x = np.indices((h, w))
    # A border model is a condition of this test, not of a natural world image.
    border = (np.minimum(x, w - x) < 0.048 * w) | (y < h * 0.049)
    border &= ~cv2.dilate(mask.astype("B"), disk(12)).astype(bool)
    result = np.zeros_like(mask)

    def unavailable(reason):
        return Anomaly("insufficient", [], result, 0.0, reason)

    if border.mean() < 0.04:
        return unavailable("border")
    lab = cv2.cvtColor(
        cv2.GaussianBlur(rgb, (0, 0), max(1.0, 1.4 * scale)), cv2.COLOR_RGB2LAB
    ).astype("f")
    uv = lab[..., 1:]
    datum = np.median(uv[border], axis=0)
    distance = np.linalg.norm(uv - datum, axis=2)
    boundary = float(np.percentile(distance[border], 94))
    if boundary > 8.0:
        return unavailable("background")
    chroma = distance > max(6.0, boundary * 1.6)
    sensitivity = float(chroma[mask].mean())
    if sensitivity < 0.40:
        return unavailable("low_contrast")
    outside = cv2.dilate(mask.astype("B"), disk(7)) == 0
    use = (outside & chroma).astype("B")
    use = cv2.morphologyEx(use, cv2.MORPH_OPEN, disk(2))
    clean = cv2.morphologyEx(use, cv2.MORPH_CLOSE, disk(3))
    n, ids, stats, _ = cv2.connectedComponentsWithStats(clean)
    items = []
    # Distinguish an edge sliver from an independent fragment. Score directional
    # variation and mirror agreement as supporting, not mandatory evidence.
    clearance = cv2.distanceTransform((~mask).astype("B"), cv2.DIST_L2, 5)
    for k in range(1, n):
        x0, y0, dx, dy, area = map(int, stats[k])
        if area < h * h * 0.0005 or min(dx, dy) < h * 0.019:
            continue
        region = ids == k
        far = np.percentile(clearance[region], 75) / h
        if far < 0.026:
            continue
        a, b = normal[:, region]
        variation = float(np.mean([np.linalg.norm(t.std(0)) for t in (a, b)]))
        agreement = float(np.median(np.sum(a * b, 1)))
        sure = variation > 0.13 and agreement > 0.62 and area >= 0.001 * h * h
        items.append(
            dict(
                box=[x0, y0, dx, dy],
                pixels=area,
                gap=round(float(far), 4),
                angular_variation=round(variation, 4),
                agreement=round(agreement, 4),
                supported=bool(sure),
            )
        )
        result |= region
    status = (
        "failed"
        if any(r["supported"] for r in items)
        else "inspect" if items else "clear"
    )
    return Anomaly(status, items, result, sensitivity, "")
