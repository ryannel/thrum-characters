"""Bound tangential strain on all affected triangles and protect the existing profile."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized

from fields import grid
from base import triangles, ramp, unit


def gradients(p, f, stencil):
    """Two orthonormal derivatives of the scalar offset per affected triangle."""
    tri = triangles(f)
    touched = (np.diff(stencil.tocsr().indptr) > 0)[tri].any(1)
    a, b, c = tri[touched].T
    e1 = p[b] - p[a]
    e2 = p[c] - p[a]
    d = np.linalg.norm(e1, axis=1)
    h = (unit(e1) * e2).sum(1)
    height = np.linalg.norm(e2 - unit(e1) * h[:, None], axis=1)
    if min(d.min(), height.min()) < 1.0e-7:
        raise ValueError("Degenerate input")
    sx = sparse.diags(1 / d) @ (stencil[b] - stencil[a])
    sy = sparse.diags(1 / height) @ (stencil[c] - stencil[a] - sparse.diags(h) @ sx)
    return sx.tocsr(), sy.tocsr()


def profile_penalty(p, z, stencil):
    # Near the support of a sagittal profile, favour the fitted cage. Use only
    # the current mesh to define support. No second view enters this function.
    bound = z.max(1)
    y = grid(p)[:, 1]
    near = np.interp(y, np.arange(len(bound)), bound) - p[:, 2]
    strength = ramp(3.2, 0.25, near) * ramp(41, 32, abs(p[:, 0]))
    return stencil.T @ sparse.diags(1.82 * strength) @ stencil


def constrained(z, gradients, radius=0.36):
    """Nearest scalar field with pointwise gradient bounded in tangent coordinates.

    Project the auxiliary 2-vectors onto closed disks. Solve the coupled
    global step with a constant sparse factor. The final radial contraction
    enforces feasibility even if the dual residual has not converged.
    """
    g = sparse.vstack([sparse.vstack(pair) for pair in zip(*gradients)]).tocsr()

    # Many rows are inactive and never bind. Keep only neighbourhoods of
    # violations in the factorization, then check every triangle again.
    def norms(x):
        return np.linalg.norm((g @ x).reshape(2, -1), axis=0)

    active = norms(z) > 0.75 * radius
    x = z
    iterations = 0
    rho = 1.65
    for _ in range(4):
        if not active.any():
            break
        m = g[np.tile(active, 2)]
        solve = factorized((sparse.eye(len(z)) + rho * (m.T @ m)).tocsc())
        dual = np.zeros(m.shape[0])
        target = m @ x
        for step in range(72):
            v = (target + dual).reshape(2, -1)
            q = (v / np.maximum(1, np.linalg.norm(v, axis=0) / radius)).ravel()
            x = solve(z + rho * (m.T @ (q - dual)))
            target = m @ x
            dual += target - q
            iterations += 1
            if step >= 9 and abs(target - q).max() < 2.0e-4:
                break
        failed = norms(x) > radius + 0.0005
        if not np.any(failed & ~active):
            break
        active |= failed
    worst = norms(x).max()
    factor = min(1.0, radius / max(1e-8, worst))
    x *= factor
    return x, dict(
        factor=round(float(factor), 4),
        iterations=iterations,
        active=int(active.sum()),
        maxGradient=float(norms(x).max()),
    )
