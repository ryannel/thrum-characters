"""Read anterior-inferior chin motion independently of lips and enamel.

All edge arrays open toward increasing x, with positive y down. A change in
support along several directions estimates a translation of the outline.
A changing contour is not a rigid marker. Report the fit error as well as
movement, never convert a support displacement directly to a bone target.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Mandible:
    rotation: np.ndarray
    rest: np.ndarray
    current: np.ndarray
    residual: float
    upper_error: float

    def transport(self, p):
        return (p - self.rest) @ self.rotation + self.current

    @classmethod
    def from_rows(cls, v, p, upper, lower, tolerance=0.005):
        if (
            v.shape != p.shape
            or v.ndim != 2
            or v.shape[1] != 3
            or not np.isfinite(v + p).all()
            or not 0 < tolerance < 1.0
            or any(
                z.ndim != 1
                or z.dtype.kind not in "ui"
                or len(np.unique(z)) < 4
                or z.min() < 0
                or z.max() >= len(v)
                for z in (upper, lower)
            )
            or np.intersect1d(upper, lower).size
        ):
            raise ValueError("Check upper and lower rows")
        first, second = np.asarray(v[lower], float), np.asarray(p[lower], float)
        a, b = first.mean(0), second.mean(0)
        u, s, w = np.linalg.svd((first - a).T @ (second - b))
        if s[-1] < 1.0e-7 * s[0] or s[-1] < 1.0e-8 or np.linalg.det(u @ w) < 0.0:
            raise ValueError("Incomplete or mirrored arch")
        rot = u @ w
        residual = float(np.max(np.linalg.norm((first - a) @ rot + b - second, axis=1)))
        up = float(np.max(np.linalg.norm(v[upper] - p[upper], axis=1)))
        if max(up, residual) > tolerance:
            raise ValueError("Moving cranium or non-rigid arch")
        return cls(rot, a, b, residual, up)


@dataclass(frozen=True)
class Support:
    axes: np.ndarray
    xy: np.ndarray
    height: float

    def offsets(self):
        return np.einsum("ni,ni->n", self.axes, self.xy)

    @classmethod
    def sample(cls, edge, step, seed, *, reach=52.0, window=21.0):
        """seed is the neutral nose y in pixels. No recentering on a moving crop."""
        if (
            edge.ndim != 1
            or not 0 < step <= 1
            or not 0 <= seed < len(edge)
            or not 39 <= reach <= 66
            or not 16 <= window <= 25
            or np.isinf(edge).any()
        ):
            raise ValueError("Check scale and support bounds")
        x = edge * step
        y = np.arange(len(x)) * step
        nose = (abs(y - seed * step) < 23.0) & np.isfinite(x)
        if nose.sum() * step < 16.0:
            raise ValueError("Need nasal profile")
        # Follow the forward outline to its break on the upper neck. Reject
        # a crop through the subject and a tangent on the separating cut.
        use = (y > seed * step + 46.0) & (x > np.max(x[nose]) - reach)
        ids = np.flatnonzero(use)
        if (
            len(ids) * step < window
            or ids[-1] >= len(x) - 1
            or (ids[-1] - ids[0] + 1 - len(ids)) * step > 2.0
        ):
            raise ValueError("Incomplete or ambiguous lower profile")
        h = y[ids[-1]]
        roi = use & (y >= h - window)
        pts = np.c_[x, y]
        angle = np.radians(np.arange(5.0, 90.0, 10.0))
        axes = np.c_[np.cos(angle), np.sin(angle)]
        site = np.argmax(np.where(roi[:, None], pts @ axes.T, -np.inf), axis=0)
        if np.any(y[site[1:-1]] < h - window + step) or np.ptp(x[site]) < 1.0:
            raise ValueError("No reliable chin support")
        return cls(axes, pts[site], float(h))


def travel(rest, active):
    if not np.array_equal(rest.axes, active.axes):
        raise ValueError("Different directions")
    # Keep the two edge directions for validation. A change in the local
    # shape will not be explained by translation alone.
    d = active.offsets() - rest.offsets()
    a = rest.axes
    motion = np.linalg.lstsq(a[1:-1], d[1:-1], rcond=None)[0]
    residual = d - a @ motion
    return dict(
        front=float(motion[0]),
        down=float(motion[1]),
        height=active.height - rest.height,
        peak=float(abs(residual).max()),
        support=d.tolist(),
        residual=residual.tolist(),
        neutral=rest.xy.tolist(),
        active=active.xy.tolist(),
    )
