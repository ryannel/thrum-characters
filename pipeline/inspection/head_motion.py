"""Estimate the shared camera correction on a rigid subset of a registered head.

All points are lifted once from the rest frame. Callers must reserve both
the feature in question and a geographically separate verification sample.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from harness.pivot_frame import step, basis


@dataclass(frozen=True)
class Trial:
    delta: np.ndarray
    anchor: np.ndarray
    train: int
    test: int
    before: np.ndarray
    after: np.ndarray
    span: np.ndarray

    def camera(self, lens):
        return step(lens, self.anchor, self.delta)

    def json(self):
        return {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in vars(self).items()
        }


def split(uv, cell=88.0, fold=0):
    """Spatial folds independent of confidence, motion or residuals."""
    if (
        uv.ndim != 2
        or uv.shape[1] != 2
        or not np.isfinite(uv).all()
        or not 6.0 < cell < 1000.0
        or fold not in range(4)
    ):
        raise ValueError("Check spatial partition")
    x, y = np.floor(uv / cell).astype(int).T
    return ((x + 3 * y) % 4) == fold


def recover(camera, anchor, points, live, test, *, cut=0.6):
    """Fit the six camera parameters with a soft prior and robust ray loss.

    Inputs are lifted samples in mm and their registered target positions in px.
    Return the error distribution in approximate mm on the anchor plane.
    """
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or live.shape != (len(points), 2)
        or not np.isfinite(points).all()
        or not np.isfinite(live).all()
        or test.shape != (len(points),)
        or test.dtype != bool
        or test.sum() < 5
        or (~test).sum() < 14
        or not 0.03 < cut < 3.0
    ):
        raise ValueError("Check motion measurements")
    _, scale, _ = basis(camera, anchor)
    p = points[~test]
    spread = np.linalg.svd(p - p.mean(0), compute_uv=False) / np.sqrt(len(p))
    if spread[-1] < max(1.0, spread[0] * 0.03):
        raise ValueError("Insufficient depth support")

    def error(x):
        return (step(camera, anchor, x).project(points)[:, :2] - live) / scale

    regular = np.array([2.4, 2.4, 3.8, 3.8, 2.7, 2.4])

    def cost(x):
        err = error(x)[~test]
        d2 = np.sum(err**2, axis=1)
        w = np.sqrt(2 / (1.0 + np.sqrt(1.0 + d2 / cut**2)))
        return np.r_[(err * w[:, None]).ravel(), x / regular * 0.68]

    box = np.array([14.0, 14.0, 14.0, 14.0, 11.0, 17.0])
    s = least_squares(cost, np.zeros(6), bounds=(-box, box), max_nfev=120, ftol=1.0e-9)
    if not s.success or np.max(abs(s.x) / box) > 0.999:
        raise ValueError("Pose fit did not converge inside the allowed range")

    def measure(x):
        norm = np.linalg.norm(error(x), axis=1)
        return np.array([np.percentile(norm[j], [50, 90]) for j in (~test, test)])

    return Trial(
        s.x,
        anchor.copy(),
        len(p),
        int(test.sum()),
        measure(np.zeros(6)),
        measure(s.x),
        spread,
    )


def vertical(first, second, p, q):
    """Vertical distance to a ray at a measured x. Requires horizontal parallax."""
    from inspection.dense_match import fundamental

    if (
        p.ndim != 2
        or p.shape[1] != 2
        or p.shape != q.shape
        or not np.isfinite(p + q).all()
    ):
        raise ValueError("Check matched image points")
    F = fundamental(first, second)
    m = p @ F[:, :2].T + F[:, 2]
    if np.any(np.abs(m[:, 1]) <= np.linalg.norm(m[:, :2], axis=1) * 0.52):
        raise ValueError("Wrong direction for vertical comparisons")
    return -((m[:, :2] * q).sum(1) + m[:, 2]) / m[:, 1]


def choose(held, *, witnesses=None, minimum=12):
    """Select a residual camera only if separate samples beat untouched pixels.

    Columns are held count, initial median and p90, proposed median and p90.
    Each row is a new spatial split or anchor subset. Witnesses are independent
    descriptor counts, agreement counts and median residuals in the same units.
    Thresholds are development settings in nominal mm, not a sensor noise model.
    """
    t = np.asarray(held, dtype=float)
    if (
        t.ndim != 2
        or len(t) < 2
        or t.shape[1] != 5
        or not np.isfinite(t).all()
        or np.any(t < 0)
        or np.any(t[:, [1, 3]] > t[:, [2, 4]])
        or minimum < 5
        or not np.all(t[:, 0] == np.floor(t[:, 0]))
    ):
        raise ValueError("Check repeated validation measurements")
    n, b, q, c, h = t.T
    if np.min(n) < minimum:
        return "insufficient"
    if np.max(b) <= 0.15 and np.max(q) <= 0.42:
        return "stationary"
    if np.any((c > b + 0.10) | (h > q + 0.22)):
        return "regression"
    if np.any((c > b - 0.15) | (c > 0.38) | (h > q + 0.05) | (h > 0.95)):
        return "ambiguous"
    if witnesses is None:
        return "unverified"
    w = np.asarray(witnesses, dtype=float)
    if (
        w.shape != (len(t), 5)
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or np.any(w[:, 1:3] > w[:, :1])
        or not np.all(w[:, :3] == np.floor(w[:, :3]))
    ):
        raise ValueError("Invalid descriptor check")
    count, old, new, start, end = w.T
    if np.any((count < 8) | (new < 0.60 * count)):
        return "unverified"
    if np.any((new < old) | (end > start + 0.08)):
        return "regression"
    return "corrected"
