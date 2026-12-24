"""One neutral head registration for a set of fixed relative pinholes.

Apply changes to the cameras. The source mesh, jaw, expressions, and all
mouth measurements remain untouched. Angles in degrees, lengths in mm.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from harness.stage import Lens
from raster import raster


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(length <= 1.0e-7) or not np.isfinite(x).all():
        raise ValueError("Degenerate direction")
    return x / length


def transfer(cameras, old, new, transform, ratio):
    """Projecting p now equals projecting (p-old) @ transform * ratio + new."""
    if (
        np.shape(old) != (3,)
        or np.shape(new) != (3,)
        or np.shape(transform) != (3, 3)
        or not np.isfinite([*old, *new]).all()
        or not 0.1 < ratio < 10
        or not np.allclose(transform @ transform.T, np.eye(3), atol=1.0e-7)
        or np.linalg.det(transform) < 0.99999
    ):
        raise ValueError("Check registration")
    return {
        k: Lens(
            c.size,
            c.R @ transform.T,
            old + (c.origin - new) @ transform.T / ratio,
            c.focal * ratio,
            c.center,
            c.inverse * ratio,
        )
        for k, c in cameras.items()
    }


def axes(c, p):
    if c.inverse <= 0:
        raise ValueError("Perspective view required")
    z = unit(c.origin + c.R[2] / c.inverse - p)
    x = unit(np.cross(c.R[1], z))
    return np.array([x, np.cross(z, x), z])


def initialize(cameras, original, centres, eyes):
    """Initialize world scale and origin on the two neutral pupil centres.

    Parallel image axes alone are unreliable after a principal point change.
    Use rays towards the same location instead. Rotation around the line
    joining the pupils is still uncertain. Evaluate against the whole head.
    """
    if (
        np.shape(centres) != (2, 3)
        or np.shape(eyes) != (2, 3)
        or min(np.linalg.norm(np.diff(a, axis=0)) for a in (centres, eyes)) < 1.0e-4
    ):
        raise ValueError("Check pupil span")
    a, b = centres.mean(0), eyes.mean(0)
    factor = np.linalg.norm(np.diff(eyes, axis=0)) / np.linalg.norm(
        np.diff(centres, axis=0)
    )
    rot = axes(original, a).T @ axes(cameras["front"], b)
    return transfer(cameras, a, b, rot, factor)


def adjust(cameras, pivot, x):
    if np.shape(x) != (7,) or not np.isfinite(x).all():
        raise ValueError("Check global adjustment")
    rot = Rotation.from_rotvec(np.radians(x[:3])).as_matrix()
    return transfer(cameras, pivot, pivot + x[3:6], rot.T, np.exp(x[6] * 0.01))


def pupils(pose):
    p = pose.neutral[np.unique(pose.tri[pose.part == 4])]
    left = p[p[:, 0] > 0]
    right = p[p[:, 0] < 0]
    if min(len(left), len(right)) < 6:
        raise ValueError("Need both pupils")
    return np.array([right.mean(0), left.mean(0)])


@dataclass
class Silhouette:
    mask: np.ndarray
    step: float
    cutoff: float
    eyes: dict

    def __post_init__(self):
        if (
            self.mask.dtype != bool
            or self.mask.ndim != 2
            or not 0.1 <= self.step <= 10
            or not 0 < self.cutoff < self.mask.shape[0] * self.step
            or not set(self.eyes) <= set(("eyeR", "eyeL"))
        ):
            raise ValueError("Check reference")
        self.seg = self.boundary(self.mask, 0.0)
        if len(self.seg) < 36:
            raise ValueError("Missing upper contour")
        self.tree = cKDTree(self.seg)

    def boundary(self, mask, pad):
        inner = cv2.erode(mask.astype("B"), np.ones((3, 3), "B"))
        y, x = np.where(mask & (inner == 0))
        ok = (
            ((y + 0.5) * self.step - 0.5 < self.cutoff - pad)
            & (y > 0)
            & (x > 0)
            & (x < mask.shape[1] - 1)
        )
        return (np.column_stack([x[ok], y[ok]]) + 0.5) * self.step - 0.5

    def screen(self, camera, geometry, tri):
        h, w = self.mask.shape
        if not np.allclose(camera.size, [w * self.step, h * self.step]):
            raise ValueError("Check intrinsics")
        px = camera.project(geometry)
        px[:, :2] = (px[:, :2] + 0.5) / self.step - 0.5
        return raster(px, tri, w, h)

    def residual(self, camera, geometry, tri):
        hit, _, depth = self.screen(camera, geometry, tri)
        edge = self.boundary(hit >= 0, 3 * self.step)
        if len(edge) < 32:
            raise ValueError("Head outside frame")
        pix = np.rint((edge + 0.5) / self.step - 0.5).astype(int)
        v = camera.back(np.column_stack([edge, depth[pix[:, 1], pix[:, 0]]]))
        ref = self.seg[self.tree.query(edge)[1]]
        # Closest locations in both directions. One-way coverage can omit
        # an entire feature, for example the tip of a nose.
        live = self.seg[self.seg[:, 1] < self.cutoff - 3 * self.step]
        close = cKDTree(edge).query(live)[1]
        q = np.concatenate([v, v[close]])
        target = np.concatenate([ref, live])
        return q, target


def fit(
    cameras, refs, geometry, tri, centres, *, iterations=10, eye_weight=0.25, prior=0.4
):
    if (
        set(cameras) != set(refs)
        or not refs
        or not isinstance(iterations, int)
        or not 1 <= iterations <= 20
        or not 0 <= eye_weight <= 10
        or not 0.0 <= prior <= 10
        or not np.isfinite(geometry).all()
    ):
        raise ValueError("Check upper alignment")
    pivot = centres.mean(0)
    x = np.zeros(7)
    for it in range(iterations):
        cur = adjust(cameras, pivot, x)
        obs = []
        for k, r in refs.items():
            p, d = r.residual(cur[k], geometry, tri)
            n = len(p)
            weight = np.full(n, 1.0 / np.sqrt(n))
            for j, name in enumerate(("eyeR", "eyeL")):
                if name in r.eyes and eye_weight:
                    p = np.vstack([p, centres[j]])
                    d = np.vstack([d, r.eyes[name]])
                    weight = np.append(weight, eye_weight)
            diff = (cur[k].project(p)[:, :2] - d) / cur[k].focal
            scale = max(2.0, 6.0 - it)
            robust = (1 + np.sum(diff**2, axis=1) / scale**2) ** (-0.25)
            obs.append((k, p, d, (weight * robust)[:, None] / cur[k].focal))

        def objective(a):
            adjusted = adjust(cameras, pivot, a)
            return np.concatenate(
                [
                    ((adjusted[k].project(p)[:, :2] - d) * w).ravel()
                    for k, p, d, w in obs
                ]
                + [prior * a / np.array([6, 6, 6, 10, 10, 10, 5])]
            )

        limits = np.array([16.0, 16.0, 12.0, 25.0, 25.0, 25.0, 15.0])
        sol = least_squares(
            objective, x, bounds=(-limits, limits), max_nfev=20, ftol=1.0e-6
        )
        if not sol.success:
            raise ValueError("Registration failed")
        if np.max(abs(sol.x - x)) < 0.003:
            x = sol.x
            break
        x = sol.x
    return adjust(cameras, pivot, x), dict(
        changes=x.tolist(), bound=bool(np.any(sol.active_mask)), steps=it + 1
    )
