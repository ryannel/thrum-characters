"""Audit bidirectional correspondences in pixel-centre coordinates.

Images use their native aspect. Confidence and cycle closure describe
agreement of two predictions. Neither establishes a material match.
"""

from dataclasses import dataclass
import numpy as np


def grid_xy(hw):
    h, w = hw
    y, x = np.indices((h, w))
    return np.stack([x, y], axis=-1).reshape(-1, 2).astype(float)


def sample(field, xy):
    """Bilinear interpolation. Return NaN for rays beyond the sampled grid."""
    if field.ndim not in (2, 3) or xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("Check interpolation shape")
    xy = np.asarray(xy, dtype=float)
    h, w = field.shape[:2]
    if min(h, w) < 1:
        raise ValueError("Empty lattice")
    # Normalizing and undoing the pixel transform can move a boundary
    # sample a few ulps past the grid. Never clamp a genuine miss.
    clipped = np.clip(xy, 0, [w - 1, h - 1])
    ok = (np.abs(xy - clipped) < 1.0e-10).all(1) & np.isfinite(xy).all(1)
    x, y = np.where(ok[:, None], clipped, 0).T
    i, j = x.astype(int), y.astype(int)
    a, b = np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1)
    u, v = x - i, y - j
    if field.ndim == 3:
        u, v = u[:, None], v[:, None]
    r = (field[j, i] * (1 - u) + field[j, a] * u) * (1 - v) + (
        field[b, i] * (1 - u) + field[b, a] * u
    ) * v
    r[~ok] = np.nan
    return r


@dataclass(frozen=True)
class Field:
    step: int
    shape: tuple
    warp: np.ndarray
    weight: np.ndarray

    def __post_init__(self):
        if (
            len(self.shape) != 2
            or self.step < 1
            or any(k % self.step or k < self.step * 2 for k in self.shape)
            or self.warp.shape != tuple(k // self.step for k in self.shape) + (2,)
            or self.weight.shape != self.warp.shape[:2]
            or not np.isfinite(self.warp).all()
            or not np.isfinite(self.weight).all()
            or np.min(self.weight) < 0
            or np.max(self.weight) > 1
        ):
            raise ValueError("Malformed correspondence field")

    @classmethod
    def load(cls, store, name):
        h, w, s = map(int, store["grid"])
        return cls(s, (h, w), store["warp_" + name], store["overlap_" + name][..., 0])

    def grid(self):
        # The retained sample is at step//2, including for even strides.
        p = grid_xy(self.weight.shape) * self.step + self.step // 2
        return (p + 0.5) * 2 / self.shape[::-1] - 1

    def at(self, x):
        index = ((x + 1) * 0.5 * self.shape[::-1] - 0.5 - self.step // 2) / self.step
        return sample(self.warp, index), sample(self.weight, index)


def pixels(x, size):
    return (x + 1) * 0.5 * size - 0.5


@dataclass(frozen=True)
class Tracks:
    p: np.ndarray
    q: np.ndarray
    confidence: np.ndarray
    cycle: np.ndarray
    stretch: np.ndarray
    jac: np.ndarray

    def keep(self, confidence=0.5, cycle=3.0, floor=0.1, ceiling=6.0):
        if not 0 <= confidence <= 1 or not 0 < cycle < 100 or not 0 <= floor <= ceiling:
            raise ValueError("Check acceptance range")
        return (
            (self.confidence >= confidence)
            & (self.cycle <= cycle)
            & (self.stretch[:, 0] <= ceiling)
            & (self.stretch[:, 1] >= floor)
        )

    def subset(self, k):
        return Tracks(*[getattr(self, t)[k] for t in self.__dataclass_fields__])

    def sparse(self, k, cell=36.0):
        """One low-cycle, high-overlap point per occupied cell in either view."""
        if cell < 1 or k.shape != (len(self.p),) or k.dtype != bool:
            raise ValueError("Check thinning")
        order = np.flatnonzero(k)
        merit = self.confidence / (1.0 + self.cycle**2)
        order = order[np.argsort(-merit[order], kind="stable")]
        for points in (self.p, self.q):
            _, ix = np.unique(
                np.floor(points[order] / cell).astype(int), axis=0, return_index=True
            )
            order = order[np.sort(ix)]
        return order


def tracks(a, b, source, target):
    if any(
        np.shape(s) != (2,) or np.min(s) < 2 or not np.isfinite(s).all()
        for s in (source, target)
    ):
        raise ValueError("Check image sizes")
    p = a.grid()
    q = a.warp.reshape(-1, 2).astype(float)
    back, c = b.at(q)
    cycle = np.linalg.norm((back - p) * 0.5 * source, axis=1)
    score = np.minimum(c, a.weight.ravel())
    score = np.where(np.isfinite(cycle) & (((q >= -1) & (q <= 1)).all(1)), score, 0.0)
    # Smallest singular value carries the sign of the local area.
    dd = np.gradient(pixels(a.warp.astype(float), target), axis=(0, 1))
    J = np.stack(dd[::-1], axis=3).reshape(-1, 2, 2) * (
        np.asarray(a.shape[::-1]) / np.asarray(source) / a.step
    )
    xx, xy = J[:, 0, :].T
    yx, yy = J[:, 1, :].T
    s1 = np.hypot(xx + yy, yx - xy)
    s2 = np.hypot(xx - yy, yx + xy)
    return Tracks(
        pixels(p, source),
        pixels(q, target),
        score,
        cycle,
        np.c_[s1 + s2, s1 - s2] * 0.5,
        J,
    )


def fundamental(a, b):
    """x_b^T F x_a = 0 for the two metric perspective lenses."""

    def lens(c):
        if not c.inverse > 0 or not c.focal > 0:
            raise ValueError("Need perspective")
        k = c.focal / c.inverse
        e = c.origin + c.R[2] / c.inverse
        rays = c.R.T @ np.array(
            [[1 / k, 0, -c.center[0] / k], [0, -1 / k, c.center[1] / k], [0, 0, -1.0]]
        )
        return e, rays

    x, A = lens(a)
    y, B = lens(b)
    u, v, w = y - x
    F = B.T @ np.array([[0, -w, v], [w, 0, -u], [-v, u, 0]]) @ A
    if np.linalg.norm(F) < 1.0e-14:
        raise ValueError("Coincident optical centres")
    return F / np.linalg.norm(F)


def epipolar(F, p, q):
    """Signed distance of the second observation from the predicted line."""
    if F.shape != (3, 3) or p.shape != q.shape or p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("Check correspondences")
    m = p @ F[:, :2].T + F[:, 2]
    d = np.linalg.norm(m[:, :2], axis=1)
    return (np.sum(q * m[:, :2], axis=1) + m[:, 2]) / np.where(d > 1.0e-12, d, np.nan)
