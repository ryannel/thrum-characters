"""Extrema of two piecewise linear lip surfaces seen from oblique sections.

Intersect all edges with parallel vertical planes. At each column the lowest
upper lip and highest lower lip bound a possible direct ray. The ends of
each cut segment suffice because orthographic projection is linear. A
positive channel is a candidate passage. A different surface may still
occlude its far end. Always check actual first hits on the complete rig.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse


def edges(tri):
    if (
        tri.ndim != 2
        or tri.shape[1] != 3
        or tri.dtype.kind not in "iu"
        or not len(tri)
        or tri.min() < 0
        or np.any(tri == np.roll(tri, 1, axis=1))
    ):
        raise ValueError("Check tissue triangles")
    return np.unique(
        np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0
    )


def _samples(horizontal, edge, columns):
    # Half-open at a vertex. Adjacent edges can supply the same sample.
    x = horizontal[edge]
    a = x.min(1)
    b = x.max(1)
    begin = np.searchsorted(columns, a)
    end = np.searchsorted(columns, b)
    count = end - begin
    ids = np.repeat(np.arange(len(edge)), count)
    index = np.repeat(begin - (np.cumsum(count) - count), count) + np.arange(len(ids))
    i, j = edge[ids].T
    t = (columns[index] - horizontal[i]) / (horizontal[j] - horizontal[i])
    return index, sparse.csr_matrix(
        (
            np.stack((1.0 - t, t), axis=1).ravel(),
            np.stack((i, j), axis=1).ravel(),
            np.arange(0, 2 * len(i) + 1, 2),
        ),
        shape=(len(i), len(horizontal)),
    )


def _extreme(horizontal, edge, columns, yz, rot, sign):
    ids, A = _samples(horizontal, edge, columns)
    h = (A @ yz) @ rot.T
    h *= sign
    # Group edge values by station. Scatter into a small rectangular
    # workspace, retaining each contributing edge for the active cut.
    order = np.argsort(ids, kind="stable")
    size = np.bincount(ids, minlength=len(columns))
    start = size.cumsum() - size
    col = ids[order]
    k = np.arange(len(ids)) - start[col]
    pad = np.full((len(columns), size.max(initial=0) + 1), len(h), dtype=np.int32)
    pad[col, k] = order
    h = np.vstack([h, np.full((1, len(rot)), np.inf)])
    rows = np.arange(len(columns))[:, None]
    pitches = np.arange(len(rot))
    arg = np.argmin(h[pad], axis=1)
    idx = pad[rows, arg]
    return sign * h[idx, pitches], idx, A


@dataclass(frozen=True)
class Strip:
    x: np.ndarray
    pitch: np.ndarray
    width: np.ndarray
    direction: np.ndarray
    superior: sparse.csr_matrix
    inferior: sparse.csr_matrix


def channels(p, upper, lower, yaw, pitches, step=0.3, margin=0.1):
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or any(
            e.shape[1:] != (2,)
            or e.dtype.kind not in "iu"
            or not len(e)
            or e.min() < 0
            or e.max() >= len(p)
            or (e[:, 0] == e[:, 1]).any()
            for e in (upper, lower)
        )
        or np.ndim(pitches) != 1
        or not len(pitches)
        or not np.isfinite(pitches).all()
        or abs(yaw) >= 90
        or not np.isfinite(yaw)
        or np.max(np.abs(pitches)) > 90
        or not 0.01 <= step <= 10
        or not 0 <= margin <= 10
    ):
        raise ValueError("Check edge lists, geometry and angular domain")
    phi = np.deg2rad(yaw)
    c, s = np.cos(phi), np.sin(phi)
    x = c * p[:, 0] - s * p[:, 2]
    yz = np.column_stack([p[:, 1], s * p[:, 0] + c * p[:, 2]])
    theta = np.deg2rad(pitches)
    R = np.column_stack([np.cos(theta), -np.sin(theta)])
    lo = max(x[upper].min(), x[lower].min()) + margin
    hi = min(x[upper].max(), x[lower].max()) - margin
    if hi <= lo or (hi - lo) / step > 10000 or len(theta) > 361:
        raise ValueError("Check common width")
    cols = np.linspace(lo, hi, int(np.ceil((hi - lo) / step)) + 1)
    a, ia, A = _extreme(x, upper, cols, yz, R, 1)
    b, ib, B = _extreme(x, lower, cols, yz, R, -1)
    valid = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
    rows = np.flatnonzero(valid)
    diff = a[rows] - b[rows]
    k = np.argmax(diff, axis=1)
    n = np.column_stack([s * R[k, 1], R[k, 0], c * R[k, 1]])
    return Strip(
        cols[rows],
        np.asarray(pitches)[k],
        a[rows, k] - b[rows, k],
        n,
        A[ia[rows, k]],
        B[ib[rows, k]],
    )
