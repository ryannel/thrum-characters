"""Camera and rigid registration for face-local differential capture.

Use millimetres and a fixed reference photograph. Match static texture around
the skull and ears, falling back to rigid landmarks if texture is absent.
A similarity is appropriate only for nearly frontal, matched-pose targets.
"""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class Lens:
    size: np.ndarray
    R: np.ndarray
    origin: np.ndarray
    focal: float
    center: np.ndarray
    inverse: float

    def project(self, v):
        local = (v - self.origin) @ self.R.T
        k = self.focal / (1 - local[..., 2:] * self.inverse)
        return np.concatenate(
            [local[..., :2] * k * [1, -1] + self.center, local[..., 2:]], -1
        )

    def back(self, p):
        k = (1 - p[..., 2:] * self.inverse) / self.focal
        return (
            np.concatenate([(p[..., :2] - self.center) * [1, -1] * k, p[..., 2:]], -1)
            @ self.R
            + self.origin
        )

    def differential(self, v):
        p = self.project(v)
        k = 1 / (1 - p[..., 2:] * self.inverse)
        axes = self.R[:2] * np.array([[self.focal], [-self.focal]])
        return k[..., None] * (
            axes + (p[..., :2] - self.center)[..., None] * self.inverse * self.R[2]
        )


def similarity(src, dst, w, cut=1.5):
    """Robust iterated similarity, no shear or image-dependent affine squash."""
    u = np.asarray(src, dtype=float)
    v = np.asarray(dst, dtype=float)
    wt = np.asarray(w, dtype=float)
    if len(u) < 2 or np.any(wt < 0) or not np.isfinite(u + v).all():
        raise ValueError("Check registration data")
    for _ in range(12):
        if wt.sum() < 1e-10:
            raise ValueError("No common points")
        weight = wt / wt.sum()
        a = weight @ u
        b = weight @ v
        x, y = (u - a).T
        p, q = (v - b).T
        d = weight @ (x * x + y * y)
        if d < 1e-10:
            raise ValueError("Coincident anchors")
        c = weight @ (x * p + y * q) / d
        s = weight @ (x * q - y * p) / d
        R = np.array([[c, -s], [s, c]])
        t = b - a @ R.T
        err = np.linalg.norm(u @ R.T + t - v, axis=1)
        wt = w / (1 + (err / cut) ** 2)
    return np.column_stack([R, t]), err


def apply(mat, xy):
    return xy @ mat[:, :2].T + mat[:, 2]


def invert(mat):
    return cv2.invertAffineTransform(mat)


def rigid(first, next_image, marks, other):
    """Align the target back onto rest using lateral cranium, upper scalp and ears."""
    a, b = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (first, next_image)]
    ids = [
        127,
        356,
        234,
        454,
        162,
        389,
        21,
        251,
        54,
        284,
        103,
        332,
        67,
        297,
        10,
        168,
        6,
        33,
        133,
        362,
        263,
    ]
    A = marks[ids]
    B = other[ids]
    h, w = a.shape
    scale = w / 690.0
    prior, _ = similarity(A, B, np.ones(len(A)), 2 * scale)
    z = marks[468:478].mean(0)
    d = np.linalg.norm(marks[473] - marks[468])
    y, x = np.indices((h, w))
    mask = (y < z[1] - 0.57 * d) | (
        (np.abs(x - z[0]) > 1.10 * d) & (y < z[1] + 0.63 * d)
    )
    corners = cv2.goodFeaturesToTrack(
        a, 320, 0.001, 8 * scale, mask=mask.astype("u1"), blockSize=9
    )
    n = 0
    if corners is not None:
        p = corners.reshape(-1, 2)
        args = dict(
            winSize=(29, 29),
            maxLevel=2,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 45, 0.005),
        )
        q, ok, err = cv2.calcOpticalFlowPyrLK(
            a, b, p, apply(prior, p).astype("f"), **args
        )
        r, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, q, p.copy(), **args)
        keep = (
            (ok.ravel() > 0)
            & (valid.ravel() > 0)
            & (err.ravel() < 21)
            & (np.linalg.norm(r - p, axis=1) < 0.9 * scale)
            & (np.linalg.norm(q - apply(prior, p), axis=1) < 14 * scale)
        )
        n = int(keep.sum())
        A = np.vstack([A, p[keep]])
        B = np.vstack([B, q[keep]])
    weights = np.r_[np.full(len(ids), 0.32 if n >= 20 else 1.0), np.ones(n)]
    mat, err = similarity(B, A, weights, 1.35 * scale)
    if (
        abs(np.linalg.det(mat[:, :2]) - 1) > 0.38
        or abs(mat[1, 0]) > 0.14
        or np.median(err) > 4.5 * scale
    ):
        raise ValueError("Reframe or solve this as a separate camera")
    return mat, dict(
        flow=n,
        warp=mat.tolist(),
        residual_px=np.percentile(err, [50, 90, 100]).tolist(),
    )
