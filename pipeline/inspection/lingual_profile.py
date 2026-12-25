"""Transverse measurements of the visible tongue, with explicit support.

The image top edge is a first-hit observation in a particular camera. A
section is a physical property of a mesh in an anatomical coordinate system.
These quantities cannot be substituted for each other.
"""

from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from inspection.mesh_cut import section


def edge(mask):
    """Upper outline of the largest patch. NaN outside its own columns."""
    if mask.ndim != 2 or not mask.size or mask.dtype != np.bool_:
        raise ValueError("Need a 2D boolean mask")
    ix, count = ndimage.label(mask)
    if count == 0:
        return np.full(mask.shape[1], np.nan)
    main = ix == 1 + np.bincount(ix.ravel())[1:].argmax()
    return np.where(main.any(0), main.argmax(0), np.nan)


def band_weights(cols, center, width):
    """An average of the middle tenth against two supporting fifths."""
    # Symmetric boundary samples can round to opposite sides of a cutoff
    # after translation or scaling. Classify them at the same precision.
    d = np.round((np.asarray(cols) - center) / width, 12)
    m = np.abs(d) < 0.05
    left = (d > -0.37) & (d < -0.17)
    right = (d > 0.17) & (d < 0.37)
    if min(m.sum(), left.sum(), right.sum()) < 3:
        raise ValueError("Too few columns for a supported trough")
    return m / m.sum() - 0.5 * (left / left.sum() + right / right.sum())


def outline(y):
    """Broad transverse dip in image coordinates, relative to visible width."""
    ids = np.flatnonzero(np.isfinite(y))
    if len(ids) < 32 or np.any(np.diff(ids) != 1):
        raise ValueError("Need contiguous visible support")
    w = band_weights(ids, 0.5 * (ids[0] + ids[-1]), len(ids))
    return float(y[ids] @ w)


@dataclass
class UpperEdge:
    column: np.ndarray
    low: np.ndarray
    target: np.ndarray
    high: np.ndarray
    weights: np.ndarray

    @classmethod
    def from_masks(cls, core, likely, possible):
        if (
            core.shape != likely.shape
            or likely.shape != possible.shape
            or np.any(core & ~likely)
            or np.any(likely & ~possible)
        ):
            raise ValueError("Expected nested observation masks")
        lo, mid, hi = map(edge, (possible, likely, core))
        ix = np.flatnonzero(np.isfinite(hi))
        if len(ix) < 48:
            raise ValueError("Insufficient supported tongue")
        center = 0.5 * (ix[0] + ix[-1])
        ids = ix[abs(ix - center) <= 0.38 * len(ix)]
        if (
            np.any(np.diff(ix) != 1)
            or not np.all(np.isfinite(lo[ids] + mid[ids]))
            or not np.all((lo[ids] <= mid[ids]) & (mid[ids] <= hi[ids]))
        ):
            raise ValueError("Unstable component")
        return cls(ids, lo[ids], mid[ids], hi[ids], band_weights(ids, center, len(ix)))

    def dip(self):
        w = self.weights
        return [
            float(w @ y)
            for y in [
                np.where(w > 0, self.low, self.high),
                self.target,
                np.where(w > 0, self.high, self.low),
            ]
        ]

    def read(self, y):
        val = y[self.column]
        if not np.all(np.isfinite(val)):
            raise ValueError("Lost a measured column")
        outside = np.maximum.reduce(
            [self.low - val, val - self.high, np.zeros_like(val)]
        )
        return dict(
            drop=float(self.weights @ val),
            mean=float(np.mean(val - self.target)),
            abs_error=float(np.mean(abs(val - self.target))),
            unsupported=float(np.mean(outside)),
            peak=float(np.max(outside)),
        )


def coronal(p, tri, distances=(0.095, 0.15, 0.22, 0.30, 0.39)):
    """Cut planes behind the most anterior point, +y up, +z forward.

    Intersect the actual triangles, then compare the centre to the left
    and right shoulders relative to the width of that section. No camera
    offset or shading. A positive value means the centre is lower.
    """
    if np.ndim(p) != 2 or p.shape[1] != 3 or not p.size or np.ptp(p[:, 2]) <= 0:
        raise ValueError("Check shape and orientation")
    rows = []
    for f in distances:
        if not 0 < f < 1:
            raise ValueError("Section should lie inside the tongue")
        z = float(p[:, 2].max() - np.ptp(p[:, 2]) * f)
        _, lines, _ = section(p, tri, [0.0, 0.0, z], np.eye(3))
        if len(lines) < 4:
            raise ValueError("Missing surface")
        a, b = lines.transpose(1, 0, 2)
        x = np.linspace(lines[:, :, 0].min(), lines[:, :, 0].max(), 101)
        u = np.full((len(x), len(a)), np.inf)
        d = b[:, 0] - a[:, 0]
        np.divide(x[:, None] - a[:, 0], d, out=u, where=abs(d) > 1.0e-10)
        keep = (u >= -1.0e-8) & (u <= 1 + 1.0e-8)
        y = a[:, 1] + np.where(keep, u, 0.0) * (b - a)[:, 1]
        top = np.where(keep, y, -np.inf).max(1)
        bottom = np.where(keep, y, np.inf).min(1)
        if not np.isfinite(top[1:-1]).all():
            raise ValueError("Discontinuous section")
        w = band_weights(x[1:-1], x[50], np.ptp(x))
        rows.append(
            dict(
                fraction=float(f),
                depth=z,
                width=float(np.ptp(x)),
                drop=float(-top[1:-1] @ w),
                thickness=float(top[50] - bottom[50]),
                mid=float(x[50]),
            )
        )
    return rows
