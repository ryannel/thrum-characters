"""Fit an oral blade across cameras while preserving root and total volume.

Coordinates in the neutral oral frame in mm, +y superior, +z forward.
The 7 numbers control one *shape* visible in every camera. Geometry and
observations are passed separately so the same solver works on blind inputs.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
from base import ramp
from harness.lingual_volume import volume, closed, conserve

LO = np.array([-2.0, -2.0, -4.0, -1.5, -4.0, -3.0, -1.8])
HI = np.array([9.0, 8.0, 4.0, 2.0, 5.0, 5.0, 1.8])
SIGMA = np.array([4.0, 3.0, 2.0, 1.3, 1.5, 2.0, 0.7])


class Blade:
    def __init__(self, rest, pose, tri):
        if (
            rest.shape != pose.shape
            or rest.shape[1] != 3
            or not (np.isfinite(rest).all() and np.isfinite(pose).all())
        ):
            raise ValueError("Check tongue pose")
        closed(tri, len(rest))
        self.base = pose
        self.tri = tri
        self.goal = volume(rest, tri)
        self.unit = np.ptp(rest[:, 2]) / 62.0
        if (
            not 0.67 < self.unit < 1.46
            or self.goal <= 0
            or abs(volume(pose, tri) / self.goal - 1) > 0.02
        ):
            raise ValueError("Check size, volume or orientation of reference tongue")
        z = rest[:, 2] / self.unit
        self.band = ramp(z.min() + 1, -62, z) * ramp(-24, -43, z)
        stretch = ramp(-54, -24, z)
        tip = ramp(-45, -21, z)
        x, y, _ = (pose / self.unit).T
        # The thickness range follows the moving blade, including the open jaw.
        if np.sum(stretch > 0.65) < 3 or z.min() > -68:
            raise ValueError("Check tongue origin and orientation")
        lower, upper = np.percentile(y[stretch > 0.65], [5, 95])
        if upper - lower < 2:
            raise ValueError("Collapsed blade")
        height = (y - lower) / (upper - lower)
        self.modes = np.zeros((7, len(z), 3))
        self.modes[0, :, 2] = stretch
        self.modes[1, :, 1] = tip
        self.modes[2, :, 1] = ramp(-68, -34, z) * (1 - tip)
        self.modes[3, :, 0] = x * stretch / 12.0
        self.modes[4, :, 1] = stretch * ramp(0.36, 0.98, height)
        self.modes[5, :, 1] = stretch * ramp(0.52, 0.0, height)
        self.modes[6, :, 1] = stretch * x / 10.0
        self.modes *= self.unit
        self.a, self.b = np.unique(
            np.sort(np.column_stack([tri.ravel(), np.roll(tri, 1, 1).ravel()]), axis=1),
            axis=0,
        ).T
        self.original = self.lengths(pose)
        if self.original.min() < 1.0e-6:
            raise ValueError("Collapsed edge")

    def lengths(self, p):
        return np.linalg.norm(p[self.a] - p[self.b], axis=1)

    def shape(self, w):
        w = np.asarray(w)
        if (
            w.shape != (7,)
            or not np.isfinite(w).all()
            or np.any(w < LO - 1e-6)
            or np.any(w > HI + 1e-6)
        ):
            raise ValueError("Outside calibrated travel")
        v = self.base + np.einsum("i,ijk->jk", w, self.modes)
        return conserve(v, self.tri, self.goal, self.band)

    def correct(self, p):
        return conserve(p, self.tri, self.goal, self.band) - p


@dataclass(frozen=True)
class Result:
    control: np.ndarray
    shape: np.ndarray
    before: np.ndarray
    after: np.ndarray
    checked: int
    rejected: int


def search(blade, cameras, clear, *, n=420, refine=5):
    """Minimise occlusion-aware errors, checking contact before acceptance.

    Camera.score returns overlap in [0,1] and logarithmic area ratio.
    The input observations must already have passed reliability checks.
    """
    if len(cameras) < 2 or n < 1 or refine < 0:
        raise ValueError("Need distinct cameras and a search budget")

    def measure(v):
        a = np.array([c.score(v) for c in cameras])
        if (
            a.shape != (len(cameras), 2)
            or not np.isfinite(a).all()
            or np.any((a[:, 0] < 0) | (a[:, 0] > 1))
        ):
            raise ValueError("Invalid camera evidence")
        return a

    before = measure(blade.base)
    records = []

    def objective(w):
        try:
            v = blade.shape(w)
        except ValueError:
            return 5.0
        stretch = blade.lengths(v) / blade.original
        if stretch.min() < 0.42 or stretch.max() > 2.2:
            return 4.0
        data = measure(v)
        score = data[:, 0]
        area = np.abs(data[:, 1])
        loss = (
            1
            - score.mean()
            + 0.18 * (1 - score.min())
            + 0.086 * np.minimum(area, 2.0).mean()
        )
        loss += 0.001 * np.sum((w / SIGMA) ** 2) + 0.087 * np.mean(np.log(stretch) ** 2)
        loss += 0.32 * np.mean(np.maximum(0, before[:, 0] - score))
        records.append((loss, w.copy()))
        return loss

    origin = objective(np.zeros(7))
    for w in qmc.Halton(7, seed=5).random(n) * (HI - LO) + LO:
        objective(w)
    initial = sorted(records, key=lambda a: a[0])
    for cost, w in initial[:refine]:
        minimize(
            objective,
            w,
            method="Powell",
            bounds=list(zip(LO, HI)),
            options={"xtol": 0.04, "ftol": 0.0005, "maxiter": 6},
        )
    tried = []
    for cost, w in sorted(records, key=lambda a: a[0]):
        if cost >= origin - 1.0e-6:
            break
        if any(np.linalg.norm((w - u) / SIGMA) < 0.055 for u in tried):
            continue
        v = blade.shape(w)
        if clear(v):
            return Result(w, v, before, measure(v), len(records), len(tried))
        tried.append(w)
    if not clear(blade.base):
        raise ValueError("No feasible oral pose")
    return Result(np.zeros(7), blade.base, before, before, len(records), len(tried))
