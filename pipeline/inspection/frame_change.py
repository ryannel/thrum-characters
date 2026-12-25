"""Separate changes to a subject and cameras in one declared 3D frame.

A global similarity applied to a reconstructed human and to every camera
is invisible in every projected image. Take that freedom out before crossing
the old geometry and the new cameras, or the attribution can be arbitrary.
"""

from dataclasses import dataclass, replace
import numpy as np


@dataclass(frozen=True)
class Alignment:
    rotation: np.ndarray
    shift: np.ndarray
    scale: float

    @classmethod
    def match(cls, incoming, prior):
        if (
            incoming.shape != prior.shape
            or incoming.ndim != 2
            or incoming.shape[1] != 3
            or len(incoming) < 4
            or not np.isfinite(incoming).all()
            or not np.isfinite(prior).all()
        ):
            raise ValueError("Check common 3D frame")
        a, b = incoming.mean(0), prior.mean(0)
        x, y = incoming - a, prior - b
        u, w, vt = np.linalg.svd(x.T @ y)
        r = u @ vt
        if w[0] <= 0 or w[-1] < 1.0e-6 * w[0] or np.linalg.det(r) < 0.999:
            raise ValueError("Ambiguous frame or mirror")
        s = float(w.sum() / np.sum(x * x))
        if not np.isfinite(s) or s <= 0:
            raise ValueError("Invalid scale")
        return cls(r, b - s * a @ r, s)

    def apply(self, points):
        return self.scale * points @ self.rotation + self.shift

    def change(self, camera):
        return replace(
            camera,
            R=camera.R @ self.rotation,
            origin=self.apply(camera.origin),
            focal=camera.focal / self.scale,
            inverse=camera.inverse / self.scale,
        )

    def verify(self, camera, sample):
        a, b = self.change(camera).project(self.apply(sample)), camera.project(sample)
        err = float(np.abs(a[..., :2] - b[..., :2]).max())
        if not err < 1.0e-7 or not np.allclose(
            a[..., 2], b[..., 2] * self.scale, atol=1.0e-8, rtol=0.0
        ):
            raise ValueError("Alignment changed projected geometry")
        return err
