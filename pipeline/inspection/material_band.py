"""Separate changes by physical scale along the rest surface.

Each smoothing operation is one implicit diffusion step on the actual
triangles with lumped surface area. Close, disconnected sheets do not mix.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from harness.surface_response import gradient


@dataclass(frozen=True)
class Field:
    value: np.ndarray
    support: np.ndarray
    spacing: np.ndarray

    def difference(self, coarse):
        if self.value.shape != coarse.value.shape or not np.array_equal(
            self.spacing, coarse.spacing
        ):
            raise ValueError("Check surface correspondence")
        return Field(
            self.value - coarse.value,
            np.minimum(self.support, coarse.support),
            self.spacing,
        )


class Chart:
    def __init__(self, p, t):
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or not np.isfinite(p).all()
            or t.ndim != 2
            or t.shape[1] != 3
            or t.dtype.kind not in "ui"
            or not len(t)
            or t.min() < 0
            or t.max() >= len(p)
        ):
            raise ValueError("Malformed rest surface")
        self.count = len(p)
        self.index, q = np.unique(t, return_inverse=True)
        tri = q.reshape(-1, 3)
        v = np.asarray(p[self.index], float)
        a, b, c = v[tri].transpose(1, 0, 2)
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        if area.min() < 1.0e-9:
            raise ValueError("Degenerate surface")
        self.mass = np.bincount(tri.ravel(), weights=np.repeat(area / 3.0, 3))
        self.spacing = np.full(len(p), np.inf)
        self.spacing[self.index] = np.sqrt(self.mass)
        d = gradient(v, tri)
        self.lap = (d.T @ sparse.diags(np.repeat(area, 2)) @ d).tocsc()

    def blur(self, field, valid, width):
        if (
            field.ndim != 2
            or field.shape[0] != self.count
            or valid.shape != (self.count,)
            or valid.dtype != bool
            or not np.isfinite(width)
            or width <= 0.0
            or not np.isfinite(field[valid]).all()
        ):
            raise ValueError("Check motion measurements, support and width")
        view = valid[self.index]
        clean = np.where(view[:, None], field[self.index], 0.0)
        x = splu(sparse.diags(self.mass, format="csc") + (0.5 * width**2) * self.lap)
        z = x.solve(self.mass[:, None] * np.column_stack([view, clean]))
        w = z[:, 0]
        vals = np.zeros_like(field, dtype=float)
        ok = w > 1.0e-7
        vals[self.index[ok]] = z[ok, 1:] / w[ok, None]
        mask = np.zeros(self.count)
        mask[self.index] = np.clip(w, 0.0, 1.0)
        return Field(vals, mask, self.spacing)
