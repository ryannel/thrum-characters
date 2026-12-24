"""Separate wrong placement, occlusion and excess at a fixed camera.

Removing a layer is only an observability test. These are counts of first
hits, not a penetration test or a physically possible alternate expression.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from raster import raster


def footprints(camera, plane, v, t, part, layers):
    """Project each requested material separately, including hidden surfaces."""
    if len(t) != len(part) or not np.isfinite(v).all() or not layers:
        raise ValueError("Check geometry and layers")
    q = plane.clip(camera.project(v))
    result = {}
    for name, codes in layers.items():
        subset = t[np.isin(part, codes)]
        if len(subset):
            hit, _, _ = raster(q, subset, *plane.size)
            result[name] = hit >= 0
        else:
            result[name] = np.zeros(plane.size[::-1], bool)
    return result


@dataclass
class Rays:
    visible: np.ndarray
    blocked: np.ndarray
    displaced: np.ndarray
    excess: np.ndarray
    ambiguous: np.ndarray
    stats: dict


def partition(estimate, visible, footprint, front, step, uncertainty=0.0):
    """Classify strong expected pixels. Give ambiguous edges their own count.

    Evidence uncertainty is applied symmetrically to the comparison. A core
    ray within a registration radius of any visible match is ambiguous. A miss
    outside that band is blocked only if the expected layer hits the same ray.
    """
    core, outer = estimate.core, estimate.possible
    if (
        core.ndim != 2
        or front.shape != core.shape
        or any(
            q.shape != core.shape or q.dtype != bool
            for q in (core, outer, estimate.likely, visible, footprint)
        )
        or np.any(core & ~estimate.likely)
        or np.any(estimate.likely & ~outer)
        or np.any(visible & ~footprint)
        or np.any((front == 0) & footprint)
        or not 0.001 <= step <= 10
        or not 0 <= uncertainty <= 30
    ):
        raise ValueError("Check layer visibility, evidence, and scale")

    def near(mask):
        if not mask.any() or uncertainty == 0:
            return mask
        return (
            cv2.distanceTransform(
                (~mask).astype("B"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
            * step
            <= uncertainty
        )

    match = core & visible
    ambiguous = core & ~visible & near(visible)
    lost = core & ~(ambiguous | match)
    blocked = lost & footprint
    displaced = lost & ~footprint
    excess = visible & ~near(outer)

    def area(x):
        return round(float(x.sum() * step**2), 4)

    occluders = {
        str(int(tag)): area((front == tag) & blocked)
        for tag in np.unique(front[blocked])
    }
    stats = dict(
        core=area(core),
        visible=area(match),
        blocked=area(blocked),
        displaced=area(displaced),
        ambiguous=area(ambiguous),
        excess=area(excess),
        first_hits=occluders,
        margin=round(uncertainty, 4),
    )
    return Rays(match, blocked, displaced, excess, ambiguous, stats)


def record(book, case, name, rays, estimate, *, veto=False):
    s = rays.stats
    present = s["core"] >= 4.0
    reliable = present and estimate.split_dice >= 0.64 and not veto
    status = "inspect" if reliable else ("weak" if present else "insufficient")
    for field in ("blocked", "displaced"):
        book.add(
            case,
            name,
            field,
            status,
            "mm²",
            error=s[field] if reliable else None,
            tolerance=4.0,
            coverage=round(float(estimate.split_dice), 4) if present else 0.0,
            details=s,
        )
