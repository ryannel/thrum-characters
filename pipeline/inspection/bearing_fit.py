"""Calibrate relative cameras on visible upper-head matches. Keep the mouth unseen."""

from dataclasses import replace
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .dense_match import epipolar, fundamental
import numpy as np


def moved(c, x):
    r = Rotation.from_rotvec(np.radians(x[:3])).as_matrix() @ c.R
    s = np.exp(x[5] * 0.01)
    return replace(
        c, R=r, center=c.center + x[3:5], inverse=c.inverse * s, focal=c.focal * s
    )


def measure(c, d, p, q):
    f = fundamental(c, d)
    u = epipolar(f, p, q)
    v = epipolar(f.T, q, p)
    return np.c_[u, v]


def calibrate(
    cams,
    observations,
    *,
    fixed="front",
    prior=1.0,
    passes=(10.0, 4.0, 2.0),
    lockscale=False
):
    if (
        fixed not in cams
        or len(cams) < 2
        or not (np.isfinite(prior) and prior > 0)
        or not passes
        or not all(np.isfinite(v) and v > 0 for v in passes)
    ):
        raise ValueError("Check gauge and regularisation")
    keys = [k for k in cams if k != fixed]
    dim = 5 if lockscale else 6
    edges = []
    for (a, b), rows in observations.items():
        p, q = rows
        if (
            a == b
            or a not in cams
            or b not in cams
            or p.ndim != 2
            or p.shape[1] != 2
            or p.shape != q.shape
            or not np.isfinite(p).all()
            or not np.isfinite(q).all()
        ):
            raise ValueError("Check observed pixels")
        if len(p) < 12:
            continue
        edges.append((a, b, p, q))
    # A missing baseline cannot be filled by the parameter prior.
    reachable = {fixed}
    for _ in range(len(cams)):
        for a, b, *_ in edges:
            if a in reachable or b in reachable:
                reachable.update((a, b))
    if reachable != set(cams):
        raise ValueError("Disconnected camera graph")

    def unpack(x):
        return {
            fixed: cams[fixed],
            **{
                k: moved(cams[k], np.r_[u, 0.0])
                for k, u in zip(keys, x.reshape(-1, dim))
            },
        }

    def calc(c):
        return np.vstack([measure(c[a], c[b], p, q) for a, b, p, q in edges])

    x = np.zeros(len(keys) * dim)
    unit = np.tile([3.0, 3.0, 1.5, 26.0, 26.0, 2.0][:dim], len(keys))
    bounds = np.tile([16.0, 16.0, 12.0, 160.0, 160.0, 12.0][:dim], len(keys))
    wt = np.concatenate(
        [np.full(len(p), 1.0 / np.sqrt(max(100, len(p)))) for a, b, p, q in edges]
    )[:, None]
    for width in passes:

        def fun(x):
            r = calc(unpack(x))
            # Scale loss by pair support, without making a sparse pair a hard anchor.
            u = np.sqrt(2 / (1.0 + np.sqrt(1.0 + (r / width) ** 2))) * r
            return np.r_[(wt * u).ravel(), prior * x / unit]

        answer = least_squares(
            fun,
            x,
            x_scale="jac",
            bounds=(-bounds, bounds),
            max_nfev=40,
            ftol=1.0e-6,
            gtol=1.0e-6,
        )
        if not answer.success:
            raise ValueError("Camera solve failed")
        x = answer.x
    return unpack(x), {k: v.tolist() for k, v in zip(keys, x.reshape(-1, dim))}
