"""Streaming material-space deformation. No camera, normal maps or inferred muscle labels."""

from __future__ import annotations
import numpy as np


def norm(v):
    return np.linalg.norm(v, axis=-1)


def rigid_error(rest, posed, pivot, rotation):
    """Worst point error from rotation about a supplied rest joint.

    Do not subtract a per-frame centroid. A misplaced joint or a freely
    translating eyeball otherwise looks like a perfect rigid rotation.
    """
    a, b, c, R = (np.asarray(x, dtype=float) for x in (rest, posed, pivot, rotation))
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or not len(a)
        or a.shape != b.shape
        or c.shape != (3,)
        or R.shape != (3, 3)
        or not np.isfinite(a + b + c).all()
        or not np.allclose(R.T @ R, np.eye(3), atol=1.0e-6, rtol=0.0)
        or np.linalg.det(R) <= 0.0
    ):
        raise ValueError("Check joint or rotation")
    return float(norm((a - c) @ R.T + c - b).max())


def stretch(base, current, tri):
    """Principal tangent stretches and area ratio, invariant under rigid motion."""
    u, v, w = base[tri].astype(float).transpose(1, 0, 2)
    a, b, c = current[tri].astype(float).transpose(1, 0, 2)
    h = norm(v - u)
    x = norm(np.cross(v - u, w - u))
    if np.min(x) < 1.0e-9 or np.min(h) < 1.0e-8:
        raise ValueError("Degenerate triangle")
    # Define a material frame with the first axis along u to v.
    g = np.sum((w - u) * (v - u), axis=1) / h**2
    P = (b - a) / h[:, None]
    Q = ((c - a) - (b - a) * g[:, None]) * (h / x)[:, None]
    # Eigenvalues of the induced metric. Use product to avoid cancellation.
    A = np.sum(P * P, axis=1)
    B = np.sum(P * Q, axis=1)
    C = np.sum(Q * Q, axis=1)
    hi = np.sqrt(0.5 * (A + C + np.hypot(A - C, 2.0 * B)))
    area = norm(np.cross(P, Q))
    lo = area / np.maximum(hi, 1.0e-10)
    return np.column_stack([lo, hi, area])


def quant(x):
    return [round(float(a), 5) for a in np.percentile(x, [1, 50, 99])]


class Motion:
    """Track speed, velocity change, deformation and local outliers by material.

    Motion is measured in the coordinate system supplied. For small secondary
    actions pass a bone-local trajectory. Acceleration is centred on frame i−1.
    """

    def __init__(self, rest, tri, regions, fps):
        self.rest = np.asarray(rest, dtype=float)
        self.tri = np.asarray(tri)
        if (
            self.rest.ndim != 2
            or self.rest.shape[1] != 3
            or not np.isfinite(self.rest).all()
            or self.tri.shape != (len(regions), 3)
            or fps <= 0
            or not np.isfinite(fps)
            or self.tri.min() < 0
            or self.tri.max() >= len(rest)
        ):
            raise ValueError("Check reference frame")
        self.regions = {}
        for label in np.unique(regions):
            sel = np.flatnonzero(regions == label)
            self.regions[str(label)] = (sel, np.unique(self.tri[sel]))
        self.fps = float(fps)
        self.time = None
        self.v = None
        self.prev = None

    def add(self, time, vertices):
        p = np.asarray(vertices, dtype=float)
        if (
            p.shape != self.rest.shape
            or not np.isfinite(p).all()
            or not isinstance(time, int)
            or self.time is not None
            and time != self.time + 1
        ):
            raise ValueError("Material identity or frame sequence changed")
        s = stretch(self.rest, p, self.tri)
        move = norm(p - self.rest)
        speed = (p - self.prev) * self.fps if self.prev is not None else None
        accel = norm((speed - self.v) * self.fps) if self.v is not None else None
        vel = norm(speed) if speed is not None else None
        self.time = time
        self.prev = p.copy()
        self.v = speed
        data = {}
        for label, (idx, ix) in self.regions.items():
            a, b, c = s[idx].T
            worst = int(np.argmax(np.maximum(1.0 / np.maximum(a, 1.0e-8), b)))
            item = dict(
                travel=quant(move[ix]),
                short=quant(a),
                long=quant(b),
                area=quant(c),
                worst_triangle=int(idx[worst]),
                largest=float(b.max()),
                smallest=float(a.min()),
                max_travel=float(move[ix].max()),
            )
            if speed is not None:
                item.update(speed=quant(vel[ix]), max_speed=float(vel[ix].max()))
            if accel is not None:
                item.update(
                    acceleration=quant(accel[ix]),
                    max_acceleration=float(accel[ix].max()),
                    fastest_vertex=int(ix[accel[ix].argmax()]),
                )
            data[label] = item
        return data
