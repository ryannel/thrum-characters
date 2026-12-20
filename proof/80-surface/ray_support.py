"""Which depth samples could represent one point in all the fixed views?

Intersect a line with the convex supports of measured pixel *squares*. The
interval can only be too generous for a non-convex silhouette. An empty
interval certifies a conflict between this pixel centre and the other
silhouettes for these cameras. It says nothing about a different calibration.
A surviving interval does not establish visibility or a correspondence.
"""

import numpy as np
from scipy.spatial import ConvexHull


def polygon(mask, padding=0.0):
    """Convex hull of the foreground, including half-pixel margins."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or not m.any() or not np.isfinite(padding) or padding < 0:
        raise ValueError("Expected non-empty sensor support and nonnegative padding")
    y = np.flatnonzero(m.any(axis=1))
    x0 = m[y].argmax(axis=1)
    x1 = m.shape[1] - 1 - m[y, ::-1].argmax(axis=1)
    lo, hi = x0 - padding - 0.5, x1 + padding + 0.5
    a, b = y - padding - 0.5, y + padding + 0.5
    pts = np.column_stack([np.r_[lo, hi, lo, hi], np.r_[a, b, b, a]])
    return pts[ConvexHull(pts).vertices]


def cone(c, mask, padding=0.0):
    """Half-spaces n dot x + b >= 0, including the front of a pinhole."""
    xy = polygon(mask, padding)
    z = np.full(len(xy), float(c.offset[2]))
    p = c.unproject(np.column_stack([xy, z]))
    d = c.unproject(np.column_stack([xy, z + 1.0])) - p
    n = np.cross(np.roll(p, -1, axis=0) - p, d)
    n /= np.linalg.norm(n, axis=1)[:, None]
    n *= np.where(np.einsum("ij,ij->i", n, p.mean(axis=0) - p) >= 0, 1.0, -1.0)[:, None]
    plane = np.column_stack([n, -np.einsum("ij,ij->i", p, n)])
    inv = getattr(c, "inverse_distance", 0.0)
    if inv:
        plane = np.vstack([plane, np.r_[-c.R[2], c.R[2] @ c.origin + 1.0 / inv]])
    return plane


def interval(c, xy, planes, *, eps=1.0e-7):
    """Bounds in the native depth coordinate, positive toward the camera."""
    xy = np.asarray(xy, dtype=float)
    planes = np.asarray(planes, dtype=float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or planes.ndim != 2
        or planes.shape[1] != 4
        or not np.isfinite(xy).all()
        or not np.isfinite(planes).all()
        or eps < 0
        or not np.isfinite(eps)
    ):
        raise ValueError("Invalid line or plane")
    if not len(planes):
        raise ValueError("No support")
    lower = np.full(len(xy), -np.inf)
    inv = getattr(c, "inverse_distance", 0.0)
    upper = np.full(len(xy), c.offset[2] + 1.0 / inv if inv else np.inf)
    step = max(1, (1 << 19) // len(planes))
    n, b = planes[:, :3].T, planes[:, 3]
    for i in range(0, len(xy), step):
        sl = slice(i, i + step)
        z = np.zeros(len(xy[sl]))
        base = c.unproject(np.column_stack([xy[sl], z]))
        ray = c.unproject(np.column_stack([xy[sl], z + 1.0])) - base
        # A parallel ray either misses that plane entirely or adds no bound.
        slope = ray @ n
        rhs = -(base @ n + b + eps)
        plus = slope > 1.0e-12
        minus = slope < -1.0e-12
        miss = (~(plus | minus) & (rhs > 0)).any(1)
        np.divide(rhs, slope, out=rhs, where=plus | minus)
        lo = np.max(rhs, axis=1, where=plus, initial=-np.inf)
        hi = np.min(rhs, axis=1, where=minus, initial=np.inf)
        lower[sl] = np.where(miss, np.inf, lo)
        upper[sl] = np.minimum(upper[sl], hi)
    return lower, upper


def inside(c, mask, points):
    """Exact foreground pixel membership at the measured 3D position."""
    xy = c.project(points)
    x, y = np.floor(xy[:, :2] + 0.5).T.astype(int)
    ok = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
    inv = getattr(c, "inverse_distance", 0.0)
    if inv:
        ok &= (xy[:, 2] - c.offset[2]) * inv < 1
    ok[ok] = mask[y[ok], x[ok]]
    return ok
