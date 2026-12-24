"""Directional occlusion of a small patch in millimetres, independent of UVs.

Depth comparisons from a uniform spherical quadrature estimate the fraction of
unoccluded light. Use as a search proxy. Verify in a path tracer afterwards.
"""

import numpy as np
from base import unit
from raster import raster
from harness.surface import dot


def sphere(n):
    if n < 4:
        raise ValueError("Too few light directions")
    t = np.arange(n) + 0.5
    y = 1.0 - 2.0 * t / n
    a = t * np.pi * (3.0 - np.sqrt(5.0))
    r = np.sqrt(1.0 - y * y)
    return np.column_stack((r * np.cos(a), y, r * np.sin(a)))


def sky(v, t, n, directions=32, pitch=0.21, sky=0.32):
    """Cosine-weighted visibility under a gently top-lit dome."""
    v = np.asarray(v, dtype="f")
    if pitch <= 0 or n.shape != v.shape:
        raise ValueError("Invalid probe")
    size = int(np.ceil(2 * np.linalg.norm(v, axis=1).max() / pitch)) + 7
    if size > 4096:
        raise ValueError("Recenter the local patch or check scale")
    colour = np.zeros(len(v))
    total = colour.copy()
    for s in sphere(directions):
        x = unit(np.array([s[2], 0.0, -s[0]]))
        R = np.stack([x, np.cross(s, x), s]).astype("f")
        p = v @ R.T
        p[:, :2] = p[:, :2] / pitch + size // 2
        w = dot(n, s)
        ids = np.flatnonzero(w > 0.015)
        if not len(ids):
            continue
        depth = raster(p, t, size, size)[2]
        x, y = np.rint(p[ids, :2]).astype(int).T
        delta = depth[y, x] - p[ids, 2]
        cosine = w[ids]
        # Bias is in mm, not a z-buffer value. Allow one texel of movement
        # along the projected tangent plane at grazing incidence.
        near = pitch * (
            0.35 + 0.64 * np.sqrt(np.maximum(0.0, 1.0 - cosine**2)) / cosine
        )
        free = np.clip(1.0 - (delta - near) / (0.75 * pitch), 0.0, 1.0)
        total[ids] += cosine
        colour[ids] += cosine * free * (1 + sky * s[1])
    return colour / np.maximum(total, 1.0e-10)
