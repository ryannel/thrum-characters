"""Two-view diagnostic for the extremes of visible silhouettes.

Under affine projection of a rigid object, a direction exists in each
image along which every point has the same coordinate, up to scale and
offset. This also applies to the extrema of each complete silhouette.
The cameras are unknown here. A detected edge may be obscured and a
pinhole view need not be affine. Check prediction on omitted objects,
different crops of the same view, and actual mismatches.
"""

import cv2
import numpy as np


def polygon(mask, factor=1.0):
    if mask.ndim != 2 or mask.dtype != bool or not 0.1 <= factor <= 10:
        raise ValueError("Check outline input")
    y, x = np.where(mask)
    if len(y) < 6 or np.ptp(x) < 2 or np.ptp(y) < 2:
        raise ValueError("Insufficient outline")
    p = np.column_stack([x, y]) - (np.array(mask.shape[::-1]) - 1.0) * 0.5
    contour = cv2.convexHull(np.float32(p * factor))[:, 0].astype(float)
    if len(contour) < 3:
        raise ValueError("Degenerate silhouette")
    return contour


def extrema(edges, max_angle=18.0, intervals=73):
    if not (
        0.0 < max_angle <= 50
        and isinstance(intervals, int)
        and 3 <= intervals <= 361
        and len(edges) >= 5
    ):
        raise ValueError("Check search grid")
    direction = np.linspace(-max_angle, max_angle, intervals)
    theta = np.radians(direction)
    axis = np.stack([np.sin(theta), np.cos(theta)])
    values = []
    for edge in edges:
        if (
            np.ndim(edge) != 2
            or edge.shape[1] != 2
            or len(edge) < 3
            or not np.isfinite(edge).all()
        ):
            raise ValueError("Check projected polygon")
        v = edge @ axis
        if np.min(np.ptp(v, axis=0)) < 1.0e-5:
            raise ValueError("Collapsed polygon")
        values.append(np.stack([v.min(0), v.max(0)], axis=-1))
    return np.stack(values, axis=1), direction


def select_directions(a, b, direction, select):
    x = a[:, select].reshape(len(a), -1)
    y = b[:, select].reshape(len(b), -1)
    u = x - x.mean(1, keepdims=True)
    v = y - y.mean(1, keepdims=True)
    xy = u @ v.T
    xx = np.sum(u * u, axis=1)[:, None]
    yy = np.sum(v * v, axis=1)[None, :]
    scale = np.clip(xy / xx, 0.7, 1.42)
    err = yy - 2 * xy * scale + xx * scale**2
    i, j = np.unravel_index(err.argmin(), err.shape)
    s = scale[i, j]
    offset = y[j].mean() - x[i].mean() * s
    miss = a[i] * s + offset - b[j]
    return dict(
        angle=[float(direction[i]), float(direction[j])],
        scale=float(s),
        shift=float(offset),
        limited=bool(
            i in (0, len(a) - 1) or j in (0, len(b) - 1) or s <= 0.7 or s >= 1.42
        ),
        delta=miss.tolist(),
    )


def compare_edges(first, second, max_angle=18.0, intervals=73):
    """Match fixed correspondence keys. Omit a complete crown per fold.

    The common screen direction, scale and shift are all fitted afresh
    without either end of the withheld observation. Never compare the RMS
    of two permutations that use different subsets.
    """
    if set(first) != set(second):
        raise ValueError("Different groups")
    keys = sorted(first)
    (a, t), (b, _) = [
        extrema([g[k] for k in keys], max_angle, intervals) for g in (first, second)
    ]
    test = np.eye(len(keys), dtype=bool)
    tried = [select_directions(a, b, t, ~e) for e in test]
    held = np.array([v["delta"][i] for i, v in enumerate(tried)])
    fit = select_directions(a, b, t, np.ones(len(keys), bool))
    return dict(
        keys=keys,
        joint=fit,
        held=held.tolist(),
        folds=tried,
        fitted=float(np.sqrt(np.mean(np.square(fit["delta"])))),
        predicted=float(np.sqrt(np.mean(held**2))),
        limits=sum(x["limited"] for x in tried),
    )


def ranking(cost):
    """Each row is a fully matched trial. Diagonal is the known pairing."""
    d = np.asarray(cost, float)
    if (
        d.ndim != 2
        or d.shape[0] != d.shape[1]
        or len(d) < 2
        or not np.isfinite(d).all()
        or np.min(d) < 0
    ):
        raise ValueError("Check repeated observations")
    match = np.diag(d)
    other = np.where(np.eye(len(d), dtype=bool), np.inf, d).min(axis=1)
    return dict(
        cost=d.tolist(),
        closest=np.argmin(d, axis=1).tolist(),
        advantage=(other - match).tolist(),
        wins=int(sum(match < other)),
    )
