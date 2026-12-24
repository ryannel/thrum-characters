"""Fit editable coarse control points to a smooth sample of the finished sculpt.

High resolution reference geometry stays in its original material coordinates.
Moving one layer has to subtract exactly its contribution to the next layer.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from base import catmull
from harness.elastic import all_halves, limit_operator
from harness.surface import adjacency, ratio


def projection(q, count, stages):
    m = sparse.eye(count, format="csr")
    for _ in range(stages):
        op, q = catmull(m.shape[0], q)
        m = op @ m
    return limit_operator(q, m.shape[0]) @ m, q


def match(v, q, observed, active, *, steps=2, bend=0.024, pin=0.009):
    """Inverse subdivision with regularisation in material coordinates."""
    if steps not in (1, 2) or bend < 0 or pin < 0:
        raise ValueError("Check number of levels and regularization")
    ids = np.flatnonzero(active)
    if not len(ids) or active.shape != (len(v),) or active.dtype != bool:
        raise ValueError("Select movable controls with a boolean array")
    A, sub = projection(q, len(v), steps)
    if observed.shape != (A.shape[0], 3) or not np.isfinite(observed).all():
        raise ValueError("Check observation dimensions or values")
    diff = observed - A @ v
    B = A[:, ids]
    _, _, e = adjacency(q, len(v))
    # A row on the smooth surface is a sample, not a separate mass.
    # Respect the samples on both sides of any fixed/free boundary.
    lap = (e.T @ e).tocsc()[:, ids]
    k = 4**steps
    lhs = (B.T @ B) / k + bend * (lap.T @ lap) + sparse.eye(len(ids)) * pin
    shift = np.zeros_like(v)
    shift[ids] = splu(lhs.tocsc()).solve((B.T @ diff) / k)
    return shift, A, diff


def safe_step(v, q, shift, minimum=0.5):
    """The oriented area is quadratic in the step, test the entire interval."""
    if not 0 < minimum < 1:
        raise ValueError("Check required signed area")
    t = all_halves(q)
    t = t[np.any(np.any(shift != 0, axis=1)[t], axis=1)]
    if not len(t):
        return 1.0, 1.0
    lim = limit_operator(q, len(v))
    step = 1.0
    for p, d in ((v, shift), (lim @ v, lim @ shift)):
        f = ratio(p, p + d, t)
        g = ratio(p, p - d, t)
        a = (f + g) / 2 - 1
        b = (f - g) / 2
        critical = -b / (2 * np.maximum(a, 1e-20))

        def floor(x):
            z = np.where(a > 0, np.clip(critical, 0, x), x)
            return min(1.0, float((1 + z * (b + z * a)).min()))

        if floor(step) < minimum:
            left, right = 0.0, step
            for _ in range(25):
                mid = (left + right) / 2
                if floor(mid) < minimum:
                    right = mid
                else:
                    left = mid
            step = left
    lower = min(
        float(ratio(p, p + step * d, t).min())
        for p, d in ((v, shift), (lim @ v, lim @ shift))
    )
    return step, lower


def local_fit(v, q, shift, minimum=0.5):
    """Backtrack only failing neighbourhoods, then certify the full path."""
    from harness.surface import damp_foldovers

    _, _, D = adjacency(q, len(v))
    result, weights = damp_foldovers(v, v + shift, all_halves(q), D, minimum)
    return result - v, weights
