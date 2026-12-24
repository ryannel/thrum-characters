"""A signed local cloth-contact adjustment in millimetres, independent of colour.

The adjustable parameter represents an artist's assumption on the unclamped
rest surface. Neither the cloth thickness nor the shape behind it is observable
from an isolated photograph. Neutral always means the original fitted shape.
"""

from dataclasses import dataclass
import numpy as np
from base import normals
from harness.elastic import all_halves, limit_operator
from harness.surface import ratio
from harness.space import base, BODY, delta


@dataclass(frozen=True)
class Clearance:
    name: str
    centre: np.ndarray
    rim: np.ndarray
    direction: np.ndarray
    change: np.ndarray
    area: float
    bound: float

    def height(self, points):
        """Normal offset of the patch above its surrounding ring, in mm."""
        return float(
            1000
            * self.direction
            @ (np.mean(points[self.centre], axis=0) - np.mean(points[self.rim], axis=0))
        )


def grow(q, chosen):
    return np.setdiff1d(np.unique(q[np.isin(q, chosen).any(axis=1)]), chosen)


def make(v, q, core, name, bound=2.0):
    """Align the adjustment with a broad local normal. Measure at subdivision limit."""
    if not 0 < bound <= 2 or not np.isfinite(v).all() or len(core) < 3:
        raise ValueError("Check extent and contact patch")
    rim = grow(q, core)
    apron = grow(q, np.r_[core, rim])
    if not len(rim) or not len(apron):
        raise ValueError("Need a patch with two surrounding rings")
    L = limit_operator(q, len(v))
    surface = L @ v
    n = normals(surface, q)[rim].mean(0)
    if np.linalg.norm(n) < 0.6:
        raise ValueError("Incoherent annulus")
    n = n / np.linalg.norm(n)
    profile = np.zeros(len(v))
    profile[core] = 1
    profile[rim] = 0.16
    profile[apron] = 0.009
    limit = L @ profile
    step = limit[core].mean() - limit[rim].mean()
    if step < 0.26:
        raise ValueError("Cannot calibrate physical response")
    motion = profile[:, None] * n * (0.001 / step)
    t = all_halves(q)
    t = t[np.any((L @ profile)[t] > 0, axis=1)]
    # Oriented area projected onto each rest normal is affine in the slider
    # because every displacement is parallel. Restrict its range to preserve
    # at least half the area, for either diagonal at cage and limit.
    floors = []
    for pts, dx in ((v, motion), (surface, L @ motion)):
        floors.extend(float(ratio(pts, pts + dx * s, t).min()) for s in (-bound, bound))
    if not np.isfinite(floors).all():
        raise ValueError("Non-finite area")
    gain = min(1.0, 0.50 / max(1e-10, 1 - min(floors)))
    if gain * bound < 0.05:
        raise ValueError("Unsafe cloth contact adjustment")
    extent = np.floor(100 * gain * bound) / 100
    lower = min(
        float(ratio(pts, pts + dx * s, t).min())
        for pts, dx in ((v, motion), (surface, L @ motion))
        for s in (-extent, extent)
    )
    if lower < 0.4999:
        raise ValueError("Unstable contact control")
    return Clearance(name, core, rim, n, motion, lower, extent)


def chest(v, q):
    """Use only the support of a verified CC0 target on the stock HM08 topology."""
    from harness.surface import body_quads

    if v.shape != (BODY, 3) or not np.array_equal(q, body_quads()):
        raise ValueError("This region needs HM08 vertex order")
    support = np.linalg.norm(delta("breast/nipple-point-incr")[:BODY], axis=1) > 0
    x = base()[:BODY, 0]
    controls = []
    for sign, label in [(1, "L"), (-1, "R")]:
        core = np.flatnonzero(support & (x * sign > 0))
        if len(core) != 16:
            raise ValueError("Different contact landmark support")
        controls.append(make(v, q, core, "Chest contact mm." + label))
    if np.any(np.any(controls[0].change, axis=1) & np.any(controls[1].change, axis=1)):
        raise ValueError("Controls overlap")
    return controls
