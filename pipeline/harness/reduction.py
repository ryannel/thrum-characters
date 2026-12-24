"""Fit a sparse skin to a subdivision surface that is deformed on its control cage.

All lengths including the regularisation radius are in metres. Only the rest
surface, weights, hierarchy and bind pivots are used. No take samples enter this fit.
"""

import numpy as np


def hierarchy(parent):
    """Rows are joints. Columns are bones affected by that joint, including itself."""
    n = len(parent)
    M = np.zeros((n, n))
    for k in range(n):
        node = k
        while node != -1:
            if not 0 <= node < n or M[node, k]:
                raise ValueError("Invalid bone hierarchy")
            M[node, k] = 1.0
            node = parent[node]
    return M


def skin(reference, weights, matrices):
    count = len(reference)
    if weights.shape != (count, len(matrices)) or matrices.shape[1:] != (3, 4):
        raise ValueError("Skin dimensions")
    affine = (weights @ matrices.reshape(len(matrices), 12)).reshape(-1, 3, 4)
    return np.einsum("nij,nj->ni", affine[:, :, :3], reference) + affine[:, :, 3]


def sparse_top(weights, budget):
    if not 1 <= budget <= weights.shape[1]:
        raise ValueError("Invalid influence budget")
    selected = np.argpartition(-weights, budget - 1, axis=1)[:, :budget]
    filtered = np.zeros_like(weights)
    np.put_along_axis(
        filtered, selected, np.take_along_axis(weights, selected, axis=1), axis=1
    )
    return filtered / filtered.sum(1, keepdims=True)


def reduce_batch(Q, rhs, choices, budget):
    """Minimise one strictly convex quadratic per row on a sparse simplex.

    Prune a negative coefficient first. When a convex solution needs further
    reduction, compute the exact increase for dropping each one coefficient.
    This greedy sequence is not a global optimum over every subset.
    """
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
        A = np.ones((len(ids), k + 1, k + 1))
        A[:, :k, :k] = Q
        A[:, k, k] = 0.0
        inv = np.linalg.inv(A)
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
        penalty = sol**2 / np.maximum(
            np.diagonal(inv, axis1=1, axis2=2)[:, :k], 1.0e-15
        )
        dropped = np.where(neg, sol.argmin(1), penalty.argmin(1))
        active = np.arange(k)[None] != dropped[:, None]
        mask = active[:, :, None] & active[:, None, :]
        Q = Q[mask].reshape(len(ids), k - 1, k - 1)[~done]
        rhs = rhs[active].reshape(len(ids), k - 1)[~done]
        choices = choices[active].reshape(len(ids), k - 1)[~done]
        ids = ids[~done]
        k -= 1
    return keep, out


def reduced(
    op,
    v,
    cage,
    base,
    pivot,
    parent,
    budget=4,
    radius=0.01,
    *,
    moment=True,
    strength=None,
):
    """Fit responses to all joint rotations without using any clip or per-frame data.

    For a joint with descendant fraction f and pivot p, the reference lever
    is S[f(v-p)] on the subdivision stencil S. Carry the local detail offset
    by the average rotation. The portable approximation uses g(x-p) on the
    final vertex x. Match those levers in least squares with a weak penalty
    for changing the original weight distribution.
    """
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
        not np.all(np.isfinite(cage))
        or not np.allclose(cage.sum(1), 1)
        or np.min(cage) < -1.0e-7
    ):
        raise ValueError("Invalid source skin")
    H = hierarchy(parent).T
    G = cage @ H
    if strength is None:
        strength = np.ones(b)
    if np.shape(strength) != (b,) or np.min(strength) < 0:
        raise ValueError("Invalid rotation strengths")
    result = np.zeros((len(base), b))
    for start in range(0, len(base), 8192):
        section = slice(start, start + 8192)
        S = op[section]
        x = base[section]
        mu = S @ cage
        if not np.allclose(mu.sum(1), 1.0) or mu.min() < -1.0e-8:
            raise ValueError("Non-convex subdivision")
        prob = mu @ H
        span = np.zeros_like(mu)
        drive = np.zeros_like(mu)
        plain = S @ v
        for axis in range(3):
            lever = x[:, axis, None] - pivot[None, :, axis]
            span += lever * lever
            if moment:
                drive += lever * (
                    S @ (v[:, axis, None] * G) - plain[:, axis, None] * prob
                )
        drive = (drive + prob * span) * strength
        span *= strength
        # A joint that affects every candidate equally contributes a constant.
        # Removing such rows improves conditioning near hips, wrists and toes.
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
            M = H[options]
            M *= M.min(1, keepdims=True) == 0.0
            Q = (M * span[ids, None, :]) @ M.transpose(0, 2, 1)
            Q += radius**2 * np.eye(size)
            rhs = (
                np.einsum("ijk,ik->ij", M, drive[ids])
                + radius**2 * mu[ids[:, None], options]
            )
            columns, z = reduce_batch(Q, rhs, options, budget)
            i, j = np.where(z > 0)
            result[start + ids[i], columns[i, j]] = z[i, j]
    if not np.allclose(result.sum(1), 1) or ((result > 0).sum(1) > budget).any():
        raise ValueError("Infeasible skin")
    return result


def inverse_error(error, weights, matrices, damping=1.0e-5):
    """Take a vector-valued residual into the local morph frame, with a damped inverse."""
    if (
        error.shape != (len(weights), 3)
        or matrices.shape != (weights.shape[1], 3, 4)
        or damping <= 0
    ):
        raise ValueError("Check shape and regularisation")
    blend = (weights @ matrices[:, :, :3].reshape(-1, 9)).reshape(-1, 3, 3)
    transpose = blend.transpose(0, 2, 1)
    return np.linalg.solve(
        transpose @ blend + damping * np.eye(3), transpose @ error[:, :, None]
    )[:, :, 0]
