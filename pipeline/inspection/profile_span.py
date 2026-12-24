"""Visible upper-lip projection relative to the teeth in a profile.

Measure differences *within* one image. Whole-image translations and tooth
numbering cannot change these separations. Scale, angle, occlusion and
changes in the nose or lip can. Quantities use the nominal crop scale.
"""

from itertools import product
import numpy as np
from harness.silhouette_motion import studio_edge


def boundary(image, side):
    if side not in (-1, 1) or image.ndim not in (2, 3) or min(image.shape[:2]) < 64:
        raise ValueError("Check profile image")
    h, w = image.shape[:2]
    region = image[:, ::side]
    if image.ndim == 3:
        if image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Check profile colour")
        return studio_edge(region, (0, 0, w, h))
    if image.dtype != bool:
        raise ValueError("Expected foreground")
    x = w - 1 - np.argmax(region[:, ::-1], axis=1)
    return np.where(region.any(1) & (x < w - 1), x + 0.5, np.nan)


def landmarks(edge, upper, side, step, *, percent=98.5, reach=5.0):
    """Report witness pixels and horizontal differences with positive x anterior.

    The near upper enamel defines a vertical origin. Take the anterior
    boundaries above and below it independently for each image. Do not
    match a point on the skin to a point on the arch. The lower landmark
    is only an outline below the upper row. It can include lower teeth.
    """
    if (
        side not in (-1, 1)
        or upper.ndim != 2
        or upper.dtype != bool
        or np.shape(edge) != (upper.shape[0],)
        or not 0.03 <= step <= 0.32
        or not 96 <= percent <= 99.95
        or not 2.0 <= reach <= 8.0
    ):
        raise ValueError("Check profile band")
    h, w = upper.shape
    y, x = np.where(upper[:, ::side])
    if len(x) * step * step < 2.0:
        return None
    front = np.percentile(x, percent)
    strip = y[x >= front - 3.5 / step]
    y0, y1 = np.percentile(strip, [2, 98])
    if (y1 - y0) * step < 1.6:
        return None

    def extreme(a, b, f):
        if a < 0 or b >= h or b - a < 2:
            return None
        rows = np.arange(int(np.ceil(a)), int(np.ceil(b)))
        good = rows[np.isfinite(edge[rows])]
        if len(good) < 0.75 * len(rows):
            return None
        pos = np.percentile(edge[good], f)
        if pos < 0 or pos >= w - 1:
            return None
        return float(pos), float(np.median(good[edge[good] >= pos]))

    lip = extreme(y0 - reach / step, y0 + 1.0 / step, 92)
    nose = extreme(y0 - 43.0 / step, y0 - 11.5 / step, 98)
    lower = extreme(y1 + 0.4 / step, y1 + 6.0 / step, 92)
    if lip is None or nose is None or lower is None:
        return None
    hit = float(np.median(y[x >= front]))

    def mark(u, v):
        return [u if side == 1 else w - 1 - u, v]

    return dict(
        nose=mark(*nose),
        lip=mark(*lip),
        upper=mark(float(front), hit),
        below=mark(*lower),
        nose_to_lip=float((nose[0] - lip[0]) * step),
        nose_to_teeth=float((nose[0] - front) * step),
        overhang=float((lip[0] - front) * step),
        lower_offset=float((lower[0] - front) * step),
        band=[float(y0), float(y1)],
    )


def check(image, masks, side, step):
    if "likely" not in masks or any(v.shape != image.shape[:2] for v in masks.values()):
        raise ValueError("Check coverage")
    edge = boundary(image, side)
    trials = {}
    for (name, mask), p, r in product(
        masks.items(), (97.5, 98.5, 99.5), (4.0, 5.0, 6.0)
    ):
        trials[f"{name}_{p:g}_{r:g}"] = landmarks(
            edge, mask, side, step, percent=p, reach=r
        )
    values = [v["overhang"] for v in trials.values() if v is not None]
    return dict(
        main=trials["likely_98.5_5"],
        trials=trials,
        interval=[min(values), max(values)] if values else None,
        measured=len(values),
        attempted=len(trials),
    )


def separation(ref, rig):
    """Smallest excess across all measured settings. Abstain on missing bands."""
    if any(v["measured"] != v["attempted"] or v["main"] is None for v in [ref, rig]):
        return None
    a, b = ref["interval"]
    p, q = rig["interval"]
    return dict(
        excess=rig["main"]["overhang"] - ref["main"]["overhang"],
        minimum=p - b,
        maximum=q - a,
    )
