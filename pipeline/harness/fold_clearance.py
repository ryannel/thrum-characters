"""Local interventions for sub-millimetre folds of an animated skin cage.

Propose conservative corrections. Always re-evaluate the real deformed mesh,
including any displaced subdivision levels, before accepting a proposal.
"""

import numpy as np
from scipy import sparse
from .surface import adjacency
from .separation import axes


def falloff(q, faces):
    """Affected vertices, then one ring and a softer second ring."""
    q = np.asarray(q)
    f = np.asarray(faces)
    if (
        q.ndim != 2
        or q.shape[1] != 4
        or q.dtype.kind not in "iu"
        or not q.size
        or q.min() < 0
        or f.ndim != 1
        or not f.size
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(q)
    ):
        raise ValueError("Check skin identities")
    n = int(q.max()) + 1
    a, b, D = adjacency(q, n)
    degree = np.bincount(np.r_[a, b], minlength=n)
    if np.any(degree < 2):
        raise ValueError("Unconnected skin cage")
    W = sparse.eye(n) - sparse.diags(1.0 / degree) @ D.T @ D
    weights = np.zeros(n)
    weights[q[f]] = 1.0
    weights = np.maximum(weights, 0.36 * ((W @ weights) > 0))
    weights = np.maximum(weights, 0.29 * (W @ weights))
    return weights, W


def relax_motion(q, faces, index, motion):
    """Smooth the movement in a lining patch without smoothing rest anatomy."""
    w, W = falloff(q, faces)
    idx = np.asarray(index)
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or len(np.unique(idx)) != len(idx)
        or idx.min() < 0
        or idx.max() >= len(w)
        or motion.shape != (len(idx), 3)
        or not np.isfinite(motion).all()
    ):
        raise ValueError("Check motion correspondence")
    seen = np.zeros(len(w), bool)
    seen[idx] = True
    if np.any((~seen | ((W @ seen.astype(float)) < 0.99999)) & (w > 0)):
        raise ValueError("Movement undefined at patch rim")
    field = np.zeros((len(w), 3))
    field[idx] = motion
    return (W @ field - field) * w[:, None]


def lower_relief(q, faces, multiplier):
    w, _ = falloff(q, faces)
    if multiplier.shape != w.shape or not np.all((multiplier >= 0) & (multiplier <= 1)):
        raise ValueError("Check gain field")
    return (multiplier * (1.0 - 0.39 * w)).astype(np.float32)


def local_parting(p, triangles, pairs, index, n, margin=0.024):
    """Resolve small skin pinches along shallowest local triangle overlaps.

    Operates on *posed* triangles. Different vertex rows can be close in
    space despite being far apart in the graph. Use only for tiny contacts
    where the motion is still on the same side of the separating plane.
    Limit the displacement, then require independent contact and closure tests.
    """
    if not 0 < margin <= 0.05 or len(pairs) == 0:
        raise ValueError("Specify a small clearance and known contacts")
    a, b = triangles[pairs].transpose(1, 0, 2)
    if (
        min(a.min(), b.min()) < 0
        or max(a.max(), b.max()) >= len(index)
        or not np.isfinite(p).all()
        or np.any(a[:, :, None] == b[:, None, :])
    ):
        raise ValueError("Expected separate skin triangles")
    direction, gap = axes(p[a], p[b])
    if (
        np.any(gap < -0.1)
        or np.any(gap > 1e-6)
        or np.any(np.linalg.norm(direction, axis=1) < 0.999)
    ):
        raise ValueError("Too deep or not a reliable skin pinch")
    out = np.zeros((n, 3))
    # Project onto all nine corner inequalities. Revisit shared corners.
    for _ in range(32):
        for f, g, d in zip(a, b, direction, strict=True):
            for i in f:
                for j in g:
                    x, y = index[i], index[j]
                    deficit = margin - float((p[i] + out[x] - p[j] - out[y]) @ d)
                    if deficit > 0:
                        out[x] += 0.5 * deficit * d
                        out[y] -= 0.5 * deficit * d
    left = np.einsum("ni,nji->nj", direction, p[a] + out[index[a]]).min(1)
    right = np.einsum("ni,nji->nj", direction, p[b] + out[index[b]]).max(1)
    if np.min(left - right) < margin - 1e-5 or np.linalg.norm(out, axis=1).max() > 0.09:
        raise ValueError("Incompatible pinch constraints")
    return out


def recover_tangent(q, faces, index, rest, posed):
    """Estimate a rigid frame for each compressed region and its neighbourhood.

    Use a little of the transported *rest shape* to reopen a pinched lining.
    The input graph must contain complete support around every edited patch.
    """
    w, W = falloff(q, faces)
    idx = np.asarray(index)
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or not len(idx)
        or idx.min() < 0
        or idx.max() >= len(w)
        or len(np.unique(idx)) != len(idx)
        or rest.shape != (len(idx), 3)
        or rest.shape != posed.shape
        or not np.isfinite(rest).all()
        or not np.isfinite(posed).all()
    ):
        raise ValueError("Check pose correspondence")
    a = np.full((len(w), 3), np.nan)
    b = a.copy()
    a[idx] = rest
    b[idx] = posed
    patch = np.flatnonzero(w > 0.0)
    if not np.isfinite(a[patch]).all():
        raise ValueError("Incomplete material patch")
    count, labels = sparse.csgraph.connected_components(
        W[patch][:, patch], directed=False
    )
    out = np.zeros_like(a)
    for i in range(count):
        ids = patch[labels == i]
        weights = w[ids] / w[ids].sum()
        ca, cb = weights @ a[ids], weights @ b[ids]
        u, s, vt = np.linalg.svd((a[ids] - ca).T @ ((b[ids] - cb) * weights[:, None]))
        if s[1] < 1.0e-7:
            raise ValueError("Insufficient independent tangent directions")
        u[:, 2] *= np.linalg.det(u @ vt)
        out[ids] = ((a[ids] - ca) @ u @ vt + cb - b[ids]) * w[ids, None]
    return out
