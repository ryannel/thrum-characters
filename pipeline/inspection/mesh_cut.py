"""Plane sections in material coordinates with exact source triangle indices."""

import numpy as np


def section(points, tri, origin, frame):
    """Intersect triangles by sign and return line segments, in-plane mm and barycentrics.

    The frame rows are the two plotting axes and plane normal. Points
    exactly on the plane belong to the positive half space. Skip zero
    length segments and wholly coplanar triangles.
    """
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or tri.ndim != 2
        or tri.shape[1] != 3
        or tri.dtype.kind not in "iu"
        or frame.shape != (3, 3)
        or np.shape(origin) != (3,)
        or not np.isfinite(points).all()
        or not np.isfinite(origin).all()
        or not np.allclose(frame @ frame.T, np.eye(3), atol=1.0e-7, rtol=0.0)
        or (tri.size and (tri.min() < 0 or tri.max() >= len(points)))
    ):
        raise ValueError("Check section frame and geometry")
    local = (points - origin) @ frame.T
    z = local[tri, 2]
    neg = z < 0.0
    idx = np.flatnonzero(neg.any(1) & ~neg.all(1))
    edge = neg[idx] != np.roll(neg[idx], -1, axis=1)
    ri, j = np.nonzero(edge)
    k = (j + 1) % 3
    a = z[idx[ri], j]
    b = z[idx[ri], k]
    t = a / (a - b)
    weights = np.zeros((len(j), 3))
    weights[np.arange(len(j)), j] = 1.0 - t
    weights[np.arange(len(j)), k] = t
    weights = weights.reshape(-1, 2, 3)
    seg = weights @ local[tri[idx], :2]
    keep = np.linalg.norm(seg[:, 0] - seg[:, 1], axis=1) > 1.0e-9
    return idx[keep], seg[keep], weights[keep]


def interior(lines, width, height):
    """Even/odd coverage of a closed section at integer pixel centres."""
    if (
        lines.ndim != 3
        or lines.shape[1:] != (2, 2)
        or not np.isfinite(lines).all()
        or min(width, height) <= 0
        or max(width, height) > 16384
    ):
        raise ValueError("Check section image")
    result = np.zeros((height, width), np.uint8)
    for (x, y), (u, v) in lines:
        if v == y:
            continue
        lo = max(0, int(np.ceil(min(y, v))))
        hi = min(height, int(np.ceil(max(y, v))))
        if hi <= lo:
            continue
        r = np.arange(lo, hi)
        col = np.ceil(x + (u - x) * ((r - y) / (v - y))).clip(0, width).astype(int)
        ok = col < width
        result[r[ok], col[ok]] ^= 1
    return np.bitwise_xor.accumulate(result, axis=1, dtype=np.uint8).astype(bool)
