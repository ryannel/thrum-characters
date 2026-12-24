"""Neutral multi-camera registration and repeatable action calibration.

The two cameras and the common identity are solved using only rest portraits.
An action never benefits from a per-part rigid fit. Lengths are model mm.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from harness.stage import Lens, apply, similarity
from harness.cranial import landmarks
from base import ramp


@dataclass(frozen=True)
class Sensor:
    size: tuple
    marks: np.ndarray
    pose: np.ndarray

    def __post_init__(self):
        if (
            len(self.size) != 2
            or min(self.size) < 64
            or self.marks.shape != (478, 2)
            or self.pose.shape != (3,)
            or not np.isfinite(self.marks).all()
            or not np.isfinite(self.pose).all()
            or abs(self.pose).max() > 64.0
        ):
            raise ValueError("Check neutral portrait")
        if not 30.0 < self.ipd < self.size[0] * 0.63:
            raise ValueError("Check pupil span")

    @property
    def ipd(self):
        return float(np.linalg.norm(self.marks[473] - self.marks[468]))

    @property
    def center(self):
        return (self.marks[473] + self.marks[468]) * 0.5

    @property
    def estimate(self):
        scale = self.ipd / max(0.6, np.cos(np.radians(self.pose[0]))) / 62.0
        return scale


def covariance(p, q):
    d2 = cdist(p, q, "sqeuclidean")
    return 4.5**2 * np.exp(-0.5 * d2 / 40.0**2) + 2.4**2 * np.exp(-0.5 * d2 / 18.0**2)


@dataclass(frozen=True)
class Warp:
    sites: np.ndarray
    coefficients: np.ndarray
    floor: float

    def delta(self, p):
        p = np.asarray(p, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise ValueError("Check positions")
        motion = np.zeros_like(p)
        active = p[:, 1] > self.floor
        motion[active] = covariance(p[active], self.sites) @ self.coefficients
        return motion * ramp(self.floor, self.floor + 50.0, p[:, 1, None])

    def __call__(self, p):
        return p + self.delta(p)

    def gradient(self, p):
        B = np.eye(3)
        return np.stack(
            [(self(p + 0.25 * b) - self(p - 0.25 * b)) / 0.5 for b in B], -1
        )


def calibrate(neutral, sensors, *, distance=1450.0, strength=1.0):
    """Bundle adjustment with a correlated 3D displacement prior.

    A scale from both eyes fixes the gauge. The focal estimate uses an
    assumed working distance, so absolute millimetres are approximate.
    """
    if not 0.0 < strength <= 3.0 or len(sensors) < 2 or distance < 520.0:
        raise ValueError("Need a neutral pair and finite regularization")
    ids, marks, noise = landmarks().T
    sites = neutral[ids.astype(int)]
    if not np.isfinite(sites).all():
        raise ValueError("Invalid vertex")
    loc = sites[0] - [0.0, 0.0, 14.0]
    K = covariance(sites, sites)
    L = np.linalg.cholesky(K + np.eye(len(K)) * 0.00001)
    marks = marks.astype(int)
    n = len(sensors)
    m = n * 6
    origin = np.r_[
        np.concatenate([np.r_[a.pose, 0.0, 0.0, 0.0] for a in sensors]),
        np.zeros(sites.size),
    ]

    def lens(v, a):
        R = Rotation.from_euler("yxz", v[:3], degrees=True).as_matrix()
        focal = a.estimate * np.exp(v[3])
        return Lens(
            np.array(a.size),
            R,
            loc,
            focal,
            a.center + v[4:] * a.estimate,
            1.0 / distance,
        )

    def decode(x):
        c = [lens(u, a) for u, a in zip(x[:m].reshape(n, 6), sensors)]
        B = x[m:].reshape(-1, 3)
        return c, np.linalg.solve(L.T, B) * strength

    def fun(x):
        cams, w = decode(x)
        p = sites + K @ w
        residuals = []
        jac = np.zeros((n * len(p) * 2, len(x)))
        M = K @ np.linalg.inv(L.T) * strength
        for j, (s, c) in enumerate(zip(sensors, cams)):
            diff = c.project(p)[:, :2] - s.marks[marks]
            scale = 1.0 / (noise * s.estimate)
            res = diff * scale[:, None]
            residuals.extend(res.ravel())
            jac[j * len(p) * 2 : (j + 1) * len(p) * 2, m:] = np.einsum(
                "pi,pkl,p->pkil", M, c.differential(p), scale
            ).reshape(2 * len(p), -1)
            offset = x[j * 6 : j * 6 + 6]
            for i, axis in enumerate(np.eye(6)):
                v = (
                    lens(offset + axis * 1.0e-5, s).project(p)
                    - lens(offset - axis * 1.0e-5, s).project(p)
                )[:, :2] / 2.0e-5
                jac[j * len(p) * 2 : (j + 1) * len(p) * 2, j * 6 + i] = (
                    v * scale[:, None]
                ).ravel()
        # Smooth Huber-type residual for disputed silhouettes, Gaussian prior.
        y = np.array(residuals)
        base = 1.0 + (y / 2.5) ** 2
        reg = np.r_[np.tile([5.0, 5.0, 4.0, 0.047, 4.7, 4.7], n), np.ones(sites.size)]
        return np.r_[y / base**0.25, (x - origin) / reg], np.vstack(
            [jac * ((0.5 + 0.5 / base) / base**0.25)[:, None], np.diag(1.0 / reg)]
        )

    r = least_squares(
        lambda x: fun(x)[0], origin, jac=lambda x: fun(x)[1], max_nfev=25, ftol=1.0e-6
    )
    if not r.success:
        raise ValueError("Neutral bundle failed")
    cameras, coef = decode(r.x)
    warp = Warp(sites, coef, sites[:, 1].min() - 65.0)
    p = warp(sites)
    spans = np.linalg.svd(warp.gradient(sites), compute_uv=False)
    if spans.min() < 0.55 or spans.max() > 1.65:
        raise ValueError("Identity warp too strong")
    records = []
    for j, (s, c) in enumerate(zip(sensors, cameras)):

        def error(q):
            a = c.project(q)[:, :2] - s.marks[marks]
            return np.percentile(
                np.linalg.norm(a, axis=1) / s.estimate, [50, 90, 100]
            ).tolist()

        records.append(
            dict(
                before=error(sites),
                fitted=error(p),
                angles=r.x[j * 6 : j * 6 + 3].tolist(),
                span=[float(spans.min()), float(spans.max())],
            )
        )
    return warp, cameras, records


# Preserve canthal edges and nose bridge in the global frame. The mouth,
# brows, cheeks and forehead must be free to move. The four exterior tests
# detect a change of yaw which cannot be removed by one 2D transform.
STABLE = [33, 133, 362, 263, 168, 6, 127, 356, 234, 454, 162, 389, 21, 251]


def motion_registration(ref, shot, pitch):
    if ref.size != shot.size or not 0.03 < pitch < 1.0:
        raise ValueError("Different exposures")
    a, b = ref.marks[STABLE], shot.marks[STABLE]
    H, err = similarity(
        b,
        a,
        np.array(
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.75, 0.75, 0.7, 0.7, 0.66, 0.66, 0.65, 0.65]
        ),
        1.2 / pitch,
    )
    scale = float(np.sqrt(np.linalg.det(H[:, :2])))
    ang = float(np.linalg.norm((ref.pose - shot.pose)[:2]))
    if (
        abs(ref.pose[0] - shot.pose[0]) > 5.5
        or ang > 8.0
        or not 0.865 < scale < 1.17
        or np.median(err) * pitch > 2.25
        or np.percentile(err, 90) * pitch > 5.5
        or abs(H[1, 0]) > 0.17
    ):
        status = "Unreliable motion registration"
    else:
        status = None
    return dict(
        warp=H.tolist(),
        residual_px=np.percentile(err, [50, 90, 100]).tolist(),
        disagreement_degrees=ang,
        scale=scale,
        rejected=status,
        neutral=ref.marks.tolist(),
        marks=apply(H, shot.marks).tolist(),
    )
