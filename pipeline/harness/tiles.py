"""Camera-normal transfer across nested fields of view.

A crop is a correlated measurement. It can supply a band of slopes but
doesn't add a new camera or move the silhouette. Work in physical metres.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from base import unit, ramp
from harness.surface import dot
from raster import sample


def average(x, weight, sigma):
    """Masked Gaussian, evaluated on a coarse grid for broad colour-free offsets."""
    if sigma <= 0:
        raise ValueError("Positive radius required")
    h, w = weight.shape
    if x.shape[:2] != (h, w) or min(h, w) < 3:
        raise ValueError("Check measurement lattice")
    k = max(1, int(sigma / 4))
    shape = (max(2, w // k), max(2, h // k))

    def smooth(a):
        if k > 1:
            a = cv2.resize(a, shape, interpolation=cv2.INTER_AREA)
        a = cv2.GaussianBlur(a, (0, 0), sigma / k, borderType=cv2.BORDER_REPLICATE)
        if k > 1:
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        return a

    weight = weight.astype("f")
    if x.ndim == 3:
        return (
            smooth(x.astype("f") * weight[:, :, None])
            / np.maximum(1.0e-6, smooth(weight))[:, :, None]
        )
    return smooth(x.astype("f") * weight) / np.maximum(1.0e-6, smooth(weight))


def border(shape, margin=0.13):
    y, x = (np.arange(k, dtype="f") / (k - 1) for k in shape)
    return np.minimum(
        ramp(0.012, margin, np.minimum(x, 1 - x))[None, :],
        ramp(0.012, margin, np.minimum(y, 1 - y))[:, None],
    )


def angular(a, b):
    # Squared chord length is enough for smooth gating.
    return np.maximum(0, 2 - 2 * dot(a, b))


def residual(reference, a, b, support, pitch, radius=0.016):
    """Remove a local tilt. Suppress camera-axis changes and occlusion boundaries."""
    if pitch <= 0 or radius <= 0:
        raise ValueError("Check physical scale")
    local = unit(a + b)
    comparable = angular(reference, local)
    consistency = angular(a, b)
    ok = support & (reference[:, :, 2] > 0.14) & (local[:, :, 2] > 0.10)
    wt = (
        ok
        * border(ok.shape)
        * ramp(0.41**2, 0.12**2, comparable)
        / (1 + consistency / 0.064**2)
    )
    raw = local - reference
    trend = average(raw, wt, radius / pitch)
    correction = raw - trend
    # Soft veto near unsupported samples. Includes a full margin around opaque paint.
    dist = cv2.distanceTransform(ok.astype("u1"), cv2.DIST_L2, 5) * pitch
    weight = (
        ramp(0.0008, 0.004, dist)
        * wt
        * ramp(0.36**2, 0.19**2, dot(correction, correction))
    )
    return np.where((weight > 0)[:, :, None], correction, 0).astype("f"), weight.astype(
        "f"
    )


@dataclass
class SensorSum:
    """Combine every overlapping tile of a camera into a single normal estimate."""

    xyz: np.ndarray
    weight: np.ndarray
    strongest: np.ndarray

    @classmethod
    def empty(cls, n):
        return cls(np.zeros((n, 3)), np.zeros(n), np.zeros(n))

    def accumulate(self, ids, delta, weight):
        self.xyz[ids] += weight[:, None] * delta
        self.weight[ids] += weight
        self.strongest[ids] = np.maximum(self.strongest[ids], weight)

    def transfer(self, reference, gain=1.0):
        return unit(
            reference
            + self.xyz
            * ((gain * self.strongest) / np.maximum(1e-8, self.weight))[:, None]
        )


def add_tile(field, uv, offset, confidence):
    h, w = confidence.shape
    use = np.flatnonzero(
        (uv[:, 0] > 0) & (uv[:, 0] < w - 1) & (uv[:, 1] > 0) & (uv[:, 1] < h - 1)
    )
    if len(use):
        field.accumulate(use, sample(offset, uv[use]), sample(confidence, uv[use]))


def norm_fit(target, reference, incidence, valid, axis_gain=3.0):
    """Reject tangencies, wrong-facing surfaces and contradictory view evidence."""
    distance = angular(target, reference)
    return (
        valid
        * ramp(0.21, 0.56, incidence)
        * np.maximum(0, incidence) ** axis_gain
        * ramp(0.41**2, 0.20**2, distance)
    )


def range_fit(signal, target, weight, pitch):
    """Match one relative depth field to one reference camera with robust IRLS.

    The point map reports range increasing away from camera. The mesh Z axis
    is positive towards the camera. The intercept accounts for camera distance.
    """
    if pitch <= 0 or signal.shape != weight.shape or signal.shape != target.shape:
        raise ValueError("Check range dimensions")
    y, x = np.indices(signal.shape, dtype="f")
    x = (x - x.shape[1] / 2) * pitch
    y = (y - y.shape[0] / 2) * pitch
    ok = (weight > 0) & np.isfinite(signal) & np.isfinite(target) & (signal > 0)
    if np.count_nonzero(ok) < 200:
        raise ValueError("Too few reliable samples")
    middle = float(np.median(signal[ok]))
    center = np.median(target[ok])
    ids = np.flatnonzero(ok)
    use = ids[:: max(1, len(ids) // 36000)]
    X = np.column_stack(
        [
            middle - signal.ravel()[use],
            x.ravel()[use],
            y.ravel()[use],
            np.ones(len(use)),
        ]
    )
    truth = target.ravel()[use]
    w = weight.ravel()[use]
    prior = np.array([1.0, 0.0, 0.0, center])
    coef = prior.copy()
    reg = np.diag([0.035, 0.33, 0.33, 1e-7])
    for _ in range(6):
        res = (X @ coef - truth) / 0.009
        G = X.T * (w / (1 + res**2))
        coef = np.linalg.solve(G @ X + reg, G @ truth + reg @ prior)
    z = (middle - signal) * coef[0] + x * coef[1] + y * coef[2] + coef[3]
    z = np.where(ok, z, 0).astype("f")
    if not np.isfinite(coef).all():
        raise ValueError("Invalid depth gauge")
    return z, {
        "median_raw_m": middle,
        "scale": float(coef[0]),
        "tilt": coef[1:3].tolist(),
        "centre": float(coef[3]),
        "median_mm": round(float(np.median(abs(z[ok] - target[ok])) * 1000), 4),
    }


def range_reliability(a, b, pred, weight, pitch):
    z0, c0 = range_fit(a, pred, weight, pitch)
    z1, c1 = range_fit(b, pred, weight, pitch)
    mean = (z0 + z1) / 2.0
    delta = mean - pred
    ok = (
        (weight > 0) & (a > 0) & (b > 0) & (abs(delta) < 0.022) & (abs(z0 - z1) < 0.012)
    )
    for info in (c0, c1):
        if not 0.25 < info["scale"] < 3.0:
            ok[:] = False
    dist = cv2.distanceTransform(ok.astype("u1"), cv2.DIST_L2, 5) * pitch
    score = (
        weight
        * ramp(0.0008, 0.004, dist)
        * ramp(0.022, 0.007, abs(delta))
        / (1 + ((z0 - z1) / 0.004) ** 2)
    )
    return mean, score, (c0, c1)
