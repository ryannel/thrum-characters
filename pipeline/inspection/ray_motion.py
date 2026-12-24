"""Necessary cross-view tests with no assumptions about surface motion.

At a fixed pixel in camera A, all possible depths in all poses project onto
one line in camera B. Visible materials may change. The two cameras must
be fixed in registered coordinates and the cross-view matches must be real.
"""

from dataclasses import dataclass
from itertools import combinations
import numpy as np


@dataclass(frozen=True)
class Strip:
    count: np.ndarray
    radius: np.ndarray
    normal: np.ndarray
    offset: np.ndarray

    def residual(self, xy):
        """Signed perpendicular residuals to the middle of the narrowest strip."""
        if xy.ndim != 3 or xy.shape[0] != len(self.count) or xy.shape[2] != 2:
            raise ValueError("Check test rays")
        return (xy * self.normal[:, None]).sum(2) - self.offset[:, None]


def strip(x):
    """Minimum enclosing half-width. Missing points are pairs of NaNs.

    A tight strip around a finite non-collinear set has a supporting line
    through two hull points. Enumerating pairs is cheap for a handful of
    actions. With fewer than three actions return unknown. Coincident
    points have zero width but provide no unique direction.
    """
    if x.ndim != 3 or x.shape[2] != 2 or not 1 <= x.shape[1] <= 64:
        raise ValueError("Expected pixels by actions by two coordinates")
    good = np.isfinite(x).all(2)
    if not (good | np.isnan(x).all(2)).all():
        raise ValueError("Malformed correspondence")
    count = good.sum(1)
    value = np.full(len(x), np.inf)
    normal = np.full((len(x), 2), np.nan)
    offset = np.full(len(x), np.nan)
    u = np.where(good[..., None], x, 0.0).astype(float)
    for a, b in combinations(range(x.shape[1]), 2):
        v = u[:, a] - u[:, b]
        length = np.linalg.norm(v, axis=1)
        n = (
            np.stack([v[:, 1], -v[:, 0]], axis=1)
            / np.clip(length, 1.0e-10, None)[:, None]
        )
        side = np.sum(n[:, None] * u, axis=2)
        lo = np.where(good, side, np.inf).min(1)
        hi = np.where(good, side, -np.inf).max(1)
        r = (hi - lo) * 0.5
        use = good[:, a] & good[:, b] & (count >= 3) & (length > 1.0e-10) & (r < value)
        value[use] = r[use]
        normal[use] = n[use]
        offset[use] = (hi[use] + lo[use]) * 0.5
    value[count < 3] = np.nan
    value[np.isinf(value)] = 0.0
    return Strip(count, value, normal, offset)


@dataclass(frozen=True)
class Across:
    """One signed difference per ray and camera model, in destination pixels."""

    across: np.ndarray
    along: np.ndarray
    minimum: np.ndarray
    turn: np.ndarray


def difference(matrices, p, q0, q1, *, slack=0.0):
    """Relative test of two poses using the line direction alone.

    Also return the smallest absolute residual across the camera hypotheses,
    allowing each line to turn by up to 'slack' degrees. The intercept
    cancels. An epipole has no unique line of incidence.
    """
    F = np.asarray(matrices, float)
    if (
        F.ndim != 3
        or F.shape[1:] != (3, 3)
        or not len(F)
        or not np.isfinite(F).all()
        or p.ndim != 2
        or p.shape[1] != 2
        or p.shape != q0.shape
        or p.shape != q1.shape
        or not 0 <= slack <= 90
        or not all(np.isfinite(v).all() for v in (p, q0, q1))
    ):
        raise ValueError("Check camera hypotheses, slack and pixel pairs")
    scale = np.linalg.norm(F.reshape(len(F), -1), axis=1)
    if (scale < 1.0e-20).any():
        raise ValueError("Zero fundamental matrix")
    lines = np.einsum(
        "fij,nj->nfi", F[:, :2] / scale[:, None, None], np.c_[p, np.ones(len(p))]
    )
    size = np.linalg.norm(lines, axis=2)
    n = lines / np.where(size > 1.0e-12, size, np.nan)[..., None]
    delta = q1 - q0
    cross = (n * delta[:, None]).sum(2)
    parallel = n[..., 0] * delta[:, None, 1] - n[..., 1] * delta[:, None, 0]
    angle = np.degrees(np.arctan2(np.abs(cross), np.abs(parallel)))
    t = np.radians(slack)
    possible = (np.abs(cross) * np.cos(t) - np.abs(parallel) * np.sin(t)).clip(min=0.0)
    return Across(cross, parallel, possible.min(1), angle)


def support(points, query):
    """Signed distance to the match hull. Positive means extrapolation."""
    from scipy.spatial import ConvexHull

    if (
        points.ndim != 2
        or points.shape[1] != 2
        or np.shape(query) != (2,)
        or not np.isfinite(query).all()
        or not np.isfinite(points).all()
    ):
        raise ValueError("Check coverage points")
    if len(points) < 3 or np.linalg.matrix_rank(points - points.mean(0)) != 2:
        return dict(count=len(points), edge=None, nearest=None, quadrants=0)
    hull = ConvexHull(points)
    delta = points - query
    loop = delta[hull.vertices]
    edges = np.roll(loop, -1, axis=0) - loop
    t = (-np.sum(loop * edges, 1) / np.sum(edges**2, 1)).clip(0, 1)
    dist = np.linalg.norm(loop + t[:, None] * edges, axis=1).min()
    inside = (hull.equations[:, :2] @ query + hull.equations[:, 2] <= 1.0e-8).all()
    return dict(
        count=len(points),
        edge=float(-dist if inside else dist),
        nearest=float(np.min(np.linalg.norm(delta, axis=1))),
        quadrants=len(np.unique(delta >= 0, axis=0)),
    )
