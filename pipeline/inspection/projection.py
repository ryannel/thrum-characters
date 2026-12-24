"""Visible material, unit normals and optical depth under a calibrated lens."""

from dataclasses import dataclass
import numpy as np
from raster import raster, interp


def unit(p):
    return p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1.0e-10)


def directions(v, t):
    a, b, c = v[t].transpose(1, 0, 2)
    nn = np.cross(b - a, c - a)
    return unit(
        np.column_stack(
            [
                np.bincount(t.ravel(), weights=d.repeat(3), minlength=len(v))
                for d in nn.T
            ]
        )
    ).astype("f")


@dataclass
class Screen:
    hit: np.ndarray
    bary: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    part: np.ndarray

    def sample(self, v, t):
        out = interp(v, t, self.hit, self.bary)
        out[self.hit < 0] = 0
        return out


def draw(camera, plane, v, t, part):
    """The nearest triangle alone determines visibility. Background has ID 0."""
    if len(t) == 0 or t.shape != (len(part), 3) or min(part) < 1:
        raise ValueError("Check geometry and region codes")
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite geometry")
    proj = plane.clip(camera.project(v))
    hit, b, z = raster(proj, t, *plane.size)
    n = directions(v, t) @ camera.R.T.astype("f")
    normal = unit(interp(n, t, hit, b)).astype("f")
    ids = part[hit]
    normal[hit < 0] = 0
    ids[hit < 0] = 0
    return Screen(hit, b, z, normal, ids)
