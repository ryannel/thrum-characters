"""Sparse 4-weight joint-lever skinning reduction for portable glTF exports.

Clean, self-contained extraction of `pipeline/harness/reduction.py`.
All lengths including the regularisation radius are in metres. Only the rest
surface, weights, hierarchy, and bind pivots enter the fit (zero take samples).
"""

from __future__ import annotations

import numpy as np


def hierarchy(parent) -> np.ndarray:
    """Rows are joints. Columns are bones affected by that joint, including itself."""
    n = len(parent)
    m = np.zeros((n, n), dtype=float)
    for k in range(n):
        node = int(k)
        while node != -1:
            if not 0 <= node < n or m[node, k]:
                raise ValueError("Invalid bone hierarchy")
            m[node, k] = 1.0
            node = int(parent[node])
    return m


def skin(reference: np.ndarray, weights: np.ndarray, matrices: np.ndarray) -> np.ndarray:
    ref = np.asarray(reference, dtype=float)
    w = np.asarray(weights, dtype=float)
    mat = np.asarray(matrices, dtype=float)
    if not (np.isfinite(ref).all() and np.isfinite(w).all() and np.isfinite(mat).all()):
        raise ValueError("Non-finite skinning inputs")
    count = len(ref)
    if w.shape != (count, len(mat)) or mat.shape[1:] != (3, 4):
        raise ValueError("Skin dimensions mismatch")
    affine = (w @ mat.reshape(len(mat), 12)).reshape(-1, 3, 4)
    return np.einsum("nij,nj->ni", affine[:, :, :3], ref) + affine[:, :, 3]


def sparse_top(weights: np.ndarray, budget: int) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    if not np.isfinite(w).all() or not 1 <= budget <= w.shape[1]:
        raise ValueError("Invalid influence budget or non-finite weights")
    selected = np.argpartition(-w, budget - 1, axis=1)[:, :budget]
    filtered = np.zeros_like(w)
    np.put_along_axis(filtered, selected, np.take_along_axis(w, selected, axis=1), axis=1)
    return filtered / filtered.sum(axis=1, keepdims=True)


def reduce_batch(q: np.ndarray, rhs: np.ndarray, choices: np.ndarray, budget: int):
    """Minimise one strictly convex quadratic per row on a sparse simplex."""
    if len(choices) == 0 or budget < 1:
        raise ValueError("Check batch and budget")
    n, k = choices.shape
    ids = np.arange(n)
    out = np.zeros_like(rhs)
    keep = np.zeros_like(choices)
    while len(ids):
        if k == 1:
            out[ids, 0] = 1.0
            keep[ids, 0] = choices[:, 0]
            break
        a = np.ones((len(ids), k + 1, k + 1), dtype=float)
        a[:, :k, :k] = q
        a[:, k, k] = 0.0
        inv = np.linalg.inv(a)
        sol = inv[:, :k, k] + np.einsum("ijk,ik->ij", inv[:, :k, :k], rhs)
        neg = sol.min(1) < -1.0e-10
        done = ~neg & (k <= budget)
        if done.any():
            rows = ids[done]
            value = sol[done].clip(0.0, 1.0)
            out[rows, :k] = value / value.sum(1, keepdims=True)
            keep[rows, :k] = choices[done]
        if done.all():
            break
        penalty = sol**2 / np.maximum(np.diagonal(inv, axis1=1, axis2=2)[:, :k], 1.0e-15)
        dropped = np.where(neg, sol.argmin(1), penalty.argmin(1))
        active = np.arange(k)[None] != dropped[:, None]
        mask = active[:, :, None] & active[:, None, :]
        q = q[mask].reshape(len(ids), k - 1, k - 1)[~done]
        rhs = rhs[active].reshape(len(ids), k - 1)[~done]
        choices = choices[active].reshape(len(ids), k - 1)[~done]
        ids = ids[~done]
        k -= 1
    return keep, out


def reduced(
    op,
    v: np.ndarray,
    cage: np.ndarray,
    base: np.ndarray,
    pivot: np.ndarray,
    parent,
    budget: int = 4,
    radius: float = 0.01,
    *,
    moment: bool = True,
    strength=None,
) -> np.ndarray:
    """Fit sparse skin weights matching subdivision-stencil joint levers."""
    n, b = cage.shape
    if (
        op.shape != (len(base), n)
        or v.shape != (n, 3)
        or pivot.shape != (b, 3)
        or len(parent) != b
        or radius <= 0.0
        or not 1 <= budget <= b
    ):
        raise ValueError("Incompatible bind data")
    if (
        not np.all(np.isfinite(v))
        or not np.all(np.isfinite(base))
        or not np.all(np.isfinite(pivot))
        or not np.all(np.isfinite(cage))
        or not np.allclose(cage.sum(1), 1.0)
        or np.min(cage) < -1.0e-7
    ):
        raise ValueError("Invalid or non-finite source skin/bind data")

    h = hierarchy(parent).T
    g = cage @ h
    if strength is None:
        strength = np.ones(b, dtype=float)
    if np.shape(strength) != (b,) or np.min(strength) < 0:
        raise ValueError("Invalid rotation strengths")

    result = np.zeros((len(base), b), dtype=float)
    for start in range(0, len(base), 8192):
        section = slice(start, start + 8192)
        s = op[section]
        x = base[section]
        mu = s @ cage
        if not np.allclose(mu.sum(1), 1.0) or mu.min() < -1.0e-8:
            raise ValueError("Non-convex subdivision")
        prob = mu @ h
        span = np.zeros_like(mu)
        drive = np.zeros_like(mu)
        plain = s @ v
        for axis in range(3):
            lever = x[:, axis, None] - pivot[None, :, axis]
            span += lever * lever
            if moment:
                drive += lever * (s @ (v[:, axis, None] * g) - plain[:, axis, None] * prob)
        drive = (drive + prob * span) * strength
        span *= strength
        active = mu > 1.0e-8
        cardinal = active.sum(1)
        if (cardinal < 1).any():
            raise ValueError("No active bind candidate")
        for size in np.unique(cardinal):
            ids = np.flatnonzero(cardinal == size)
            options = np.nonzero(active[ids])[1].reshape(-1, size)
            if size == 1:
                result[ids + start, options[:, 0]] = 1.0
                continue
            m = h[options]
            m *= m.min(1, keepdims=True) == 0.0
            q = (m * span[ids, None, :]) @ m.transpose(0, 2, 1)
            q += radius**2 * np.eye(size)
            rhs = np.einsum("ijk,ik->ij", m, drive[ids]) + radius**2 * mu[ids[:, None], options]
            columns, z = reduce_batch(q, rhs, options, budget)
            i, j = np.where(z > 0)
            result[start + ids[i], columns[i, j]] = z[i, j]
    if not np.allclose(result.sum(1), 1.0) or ((result > 0).sum(1) > budget).any():
        raise ValueError("Infeasible skin")
    return result


def inverse_error(
    error: np.ndarray,
    weights: np.ndarray,
    matrices: np.ndarray,
    damping: float = 1.0e-5,
) -> np.ndarray:
    """Take a vector-valued residual into the local morph frame with damped inverse."""
    err = np.asarray(error, dtype=float)
    w = np.asarray(weights, dtype=float)
    mat = np.asarray(matrices, dtype=float)
    if (
        not (np.isfinite(err).all() and np.isfinite(w).all() and np.isfinite(mat).all())
        or err.shape != (len(w), 3)
        or mat.shape != (w.shape[1], 3, 4)
        or damping <= 0
    ):
        raise ValueError("Check shape, finiteness, and regularisation")
    blend = (w @ mat[:, :, :3].reshape(-1, 9)).reshape(-1, 3, 3)
    transpose = blend.transpose(0, 2, 1)
    return np.linalg.solve(transpose @ blend + damping * np.eye(3), transpose @ err[:, :, None])[:, :, 0]
