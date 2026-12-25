"""An image measurement on a rigid attachment to a smooth deformation.

A collection of rest positions defines the attachment. Refit one rotation
and translation at each iteration, and differentiate *that motion* rather
than moving a marked vertex independently. All lengths in nominal mm.
"""

import numpy as np
from harness.pivot_frame import differential


class Attached:
    def __init__(self, body, weights):
        if (
            body.ndim != 2
            or body.shape[1] != 3
            or weights.ndim != 2
            or len(body) != len(weights)
            or len(body) < 4
            or not np.isfinite(body).all()
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Check body and weights")
        self.pivot = body.mean(0)
        q = body - self.pivot
        self.base = q.T @ q
        if np.linalg.cond(self.base) > 1.0e6:
            raise ValueError("Ambiguous attachment")
        self.slope = q.T @ weights
        self.mean = weights.mean(0)

    def transfer(self, coeff):
        if coeff.shape[-2:] != (len(self.mean), 3) or not np.isfinite(coeff).all():
            raise ValueError("Check deformation coefficients")
        u, s, w = np.linalg.svd(self.base + self.slope @ coeff)
        R = u @ w
        if np.any(np.linalg.det(R) < 0.999) or np.any(s[..., 2] < 1.0e-7 * s[..., 0]):
            raise ValueError("Inverted or flat attachment")
        return R, self.pivot + self.mean @ coeff - self.pivot @ R

    def predict(self, position, coeff):
        if position.shape != (3,) or not np.isfinite(position).all() or coeff.ndim != 2:
            raise ValueError("Check marker")

        def where(c):
            r, t = self.transfer(c)
            return position @ r + t

        point = where(coeff)
        eps = 0.0001
        if not coeff.size:
            return point, np.zeros((3, 0))
        v = np.eye(coeff.size).reshape(-1, len(coeff), 3) * eps
        J = (where(coeff + v) - where(coeff - v)).T / (2 * eps)
        return point, J


class Landmarks:
    def __init__(self, body, weights, groups, image):
        self.payload = {}
        self.image = image
        for key, (index, p) in groups.items():
            if (
                index.dtype.kind not in "ui"
                or index.ndim != 1
                or len(index) < 4
                or index.min() < 0
                or index.max() >= len(body)
                or len(np.unique(index)) != len(index)
            ):
                raise ValueError("Invalid rigid body")
            self.payload[key] = (Attached(body[index], weights[index]), p)
        self.ready = {}

    def update(self, coeff):
        self.ready = {k: r.predict(p, coeff) for k, (r, p) in self.payload.items()}

    def project(self, key, camera, anchor, pitch):
        observations = self.image.get(key, {})
        if not observations:
            return None
        points = np.array([self.ready[k][0] for k in observations])
        targets = np.array(list(observations.values()), float)
        if (
            targets.shape != (len(points), 2)
            or not np.isfinite(targets).all()
            or not 0.03 < pitch < 2.0
        ):
            raise ValueError("Check feature targets")
        proj = differential(camera, anchor, points)[:, :2]
        material = camera.differential(points) @ np.array(
            [self.ready[k][1] for k in observations]
        )
        return (camera.project(points)[:, :2] - targets) * pitch, np.concatenate(
            [proj, material], axis=2
        ) * pitch
