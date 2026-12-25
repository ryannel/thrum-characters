"""Cross two image curves and predict their location on an unobserved camera.

A crossing is conditional on a common material edge. View-dependent occlusion
contours need a rigid control even when all observations are noise-free.
"""

from dataclasses import dataclass
import numpy as np
from harness.stage import apply, invert


@dataclass(frozen=True)
class Plane:
    lens: object
    affine: np.ndarray

    def __post_init__(self):
        if (
            self.affine.shape != (2, 3)
            or not np.isfinite(self.affine).all()
            or abs(np.linalg.det(self.affine[:, :2])) < 1e-10
        ):
            raise ValueError("Check image registration")

    def project(self, x):
        p = self.lens.project(x)
        if not np.isfinite(p).all() or np.any(1 - p[:, 2] * self.lens.inverse <= 0):
            raise ValueError("Outside camera")
        return apply(invert(self.affine), p[:, :2])

    def rays(self, xy):
        p = apply(self.affine, xy)
        x = self.lens.back(np.column_stack([p, np.zeros(len(p))]))
        d = self.lens.back(np.column_stack([p, np.ones(len(p))])) - x
        scale = np.linalg.norm(d, axis=1, keepdims=True)
        if not np.isfinite(scale).all() or (scale < 1e-9).any():
            raise ValueError("Degenerate ray")
        return x, d / scale


def segments(observations, *, limit=4.0, span=4, jump=8.0, minimum=10):
    """Split at visibility changes. Never join two ranks across a gap."""
    if not observations or limit < 0 or span < 1 or jump <= 0 or minimum < 2:
        raise ValueError("Check support policy")
    y = np.stack([q.y for q in observations])
    valid = np.all([q.valid for q in observations], axis=0) & (
        np.ptp(y, axis=0) <= limit
    )
    h = np.median(y, axis=0)
    x = np.flatnonzero(valid)
    cut = (np.diff(x) > span) | (abs(np.diff(h[x])) > jump)
    return [
        np.c_[p, h[p]]
        for p in np.split(x, np.flatnonzero(cut) + 1)
        if len(p) >= minimum
    ]


def _points(x, minimum):
    q = np.asarray(x, float)
    if q.ndim != 2 or q.shape[1] != 2 or len(q) < minimum or not np.isfinite(q).all():
        raise ValueError("Check edge points")
    return q


@dataclass(frozen=True)
class Lift:
    index: np.ndarray
    world: np.ndarray
    hits: np.ndarray
    rate: np.ndarray


def cross(first, second, query, edges, anchor, radius, *, minimum_rate=0.25):
    """Intersect the epipolar line with each finite segment in a second view.

    For each query ray clip to a ball in the common world frame. Projective
    homogeneous line values vary linearly with ray travel. Discard coincident
    rays, shallow crossings and all ambiguous depths. Rate is normal image
    speed in the second plane per unit distance along the first ray.
    """
    query = _points(query, 1)
    if (
        np.shape(anchor) != (3,)
        or not np.isfinite(anchor).all()
        or not np.isfinite([radius, minimum_rate]).all()
        or radius <= 0
        or minimum_rate <= 0
    ):
        raise ValueError("Check search volume")
    edges = [_points(q, 2) for q in edges]
    n = len(query)
    count = np.zeros(n, int)

    def empty():
        return Lift(np.empty(0, int), np.empty((0, 3)), count, np.empty(0))

    if not edges:
        return empty()
    a = np.concatenate([q[:-1] for q in edges])
    b = np.concatenate([q[1:] for q in edges])
    step = b - a
    length = np.linalg.norm(step, axis=1)
    if (length < 1e-8).any():
        raise ValueError("Coincident segment endpoints")
    normal = np.c_[-step[:, 1], step[:, 0]] / length[:, None]
    intercept = np.sum(a * normal, axis=1)
    base, d = first.rays(query)
    center = base + np.sum((anchor - base) * d, axis=1, keepdims=True) * d
    width = np.sqrt(np.clip(radius**2 - ((center - anchor) ** 2).sum(1), 0, None))

    def lines(p):
        xy = second.project(p)
        w = 1 - second.lens.project(p)[:, 2] * second.lens.inverse
        return (xy @ normal.T - intercept) * w[:, None]

    q0 = lines(center)
    slope = lines(center + d) - q0
    z = np.divide(-q0, slope, out=np.full_like(q0, np.inf), where=abs(slope) > 1e-10)
    i, j = np.where((abs(z) <= width[:, None]) & (width[:, None] > 0))
    if not len(i):
        return empty()
    x = center[i] + z[i, j, None] * d[i]
    p = second.project(x)
    w = 1 - second.lens.project(x)[:, 2] * second.lens.inverse
    u = ((p - a[j]) * step[j]).sum(1) / length[j] ** 2
    rate = abs(slope[i, j]) / w
    keep = (u >= -1.0e-7) & (u <= 1 + 1.0e-7)
    if not keep.any():
        return empty()
    # Do not silently choose a steep crossing in preference to a second,
    # shallow one. Merge duplicates on the same vertex before counting.
    order = np.lexsort((-rate, z[i, j], i))
    h = order[keep[order]]
    distinct = (np.diff(i[h]) != 0) | (abs(np.diff(z[i[h], j[h]])) > 1.0e-5)
    h = h[np.r_[True, distinct]]
    np.add.at(count, i[h], 1)
    selected = h[(count[i[h]] == 1) & (rate[h] >= minimum_rate)]
    return Lift(i[selected], x[selected], count, rate[selected])


def agreement(xy, observed, step, *, allowance=0.48):
    """Measure disagreement on comparable columns, never charging hidden gaps.

    Each reported residual uses the most favourable predicted sample in
    the specified lateral tolerance. The sign is projected minus observed
    image height. A small residual alone cannot establish correspondence.
    """
    p = _points(xy, 0)
    q = _points(observed, 1)
    if not np.isfinite([step, allowance]).all() or not step > 0 or allowance < 0:
        raise ValueError("Check units")
    if len(p) == 0:
        return np.full(len(q), np.nan)
    e = (p[:, 1, None] - q[None, :, 1]) * step
    valid = abs(p[:, 0, None] - q[None, :, 0]) * step <= allowance
    j = np.argmin(np.where(valid, abs(e), np.inf), axis=0)
    return np.where(valid.any(0), e[j, np.arange(len(q))], np.nan)
