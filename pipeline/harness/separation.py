"""Linear separating planes for nonadjacent pieces of a changing surface.

Every point in either triangle is a convex combination of its corners. Ordering
all nine opposing vertex pairs along one separating axis is sufficient to keep
the triangles apart. A finite bank of local constraints still requires a final
intersection test on the actual mesh.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree


def axes(a, b):
    if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (3, 3):
        raise ValueError("Check triangle arrays")
    p = np.roll(a, -1, 1) - a
    q = np.roll(b, -1, 1) - b
    u = np.cross(p[:, 0], p[:, 1])
    v = np.cross(q[:, 0], q[:, 1])
    cross = np.cross(p[:, :, None, :], q[:, None, :, :]).reshape(len(a), 9, 3)
    diff = a.mean(1) - b.mean(1)
    dirs = np.concatenate(
        [
            diff[:, None],
            u[:, None],
            v[:, None],
            cross,
            np.cross(u[:, None], p),
            np.cross(v[:, None], q),
        ],
        1,
    )
    dirs /= np.maximum(1.0e-19, np.linalg.norm(dirs, axis=2, keepdims=True))
    dirs *= np.where(np.einsum("ni,nki->nk", diff, dirs) < 0.0, -1.0, 1.0)[:, :, None]
    left = np.einsum("nki,nji->nkj", dirs, a).min(2)
    right = np.einsum("nki,nji->nkj", dirs, b).max(2)
    gap = left - right
    # Parallel edges give zero cross products. A zero direction reports
    # a spurious zero gap on a penetrating pair and cannot separate it.
    gap[np.einsum('nki,nki->nk', dirs, dirs) < 0.99] = -np.inf
    pick = np.arange(len(a)), gap.argmax(1)
    return dirs[pick], gap[pick]


def candidates(v, t, labels, radius):
    out = []
    p = v[t]
    centre = p.mean(1)
    lo, hi = p.min(1), p.max(1)
    h = np.linalg.norm(p - centre[:, None], axis=2).max(1)
    for k in range(labels.max()):
        i = np.flatnonzero(labels == k)
        j = np.flatnonzero(labels == k + 1)
        if not len(i) or not len(j):
            continue
        tree = cKDTree(centre[i])
        hits = tree.sparse_distance_matrix(
            cKDTree(centre[j]),
            float(h[i].max() + h[j].max() + radius),
            output_type="coo_matrix",
        )
        a, b = i[hits.row], j[hits.col]
        d = np.maximum(np.maximum(lo[a] - hi[b], lo[b] - hi[a]), 0.0)
        keep = (np.linalg.norm(d, axis=1) < radius) & ~np.any(
            t[a, :, None] == t[b, None, :], axis=(1, 2)
        )
        out.append(np.column_stack([a[keep], b[keep]]))
    return np.vstack(out) if out else np.empty((0, 2), int)


def planes(v, t, labels, displacement, *, radius=0.003, minimum=0.00038):
    if radius <= 0.0 or not 0.0 <= minimum <= radius or len(labels) != len(t):
        raise ValueError("Check neighbourhood")
    pairs = candidates(v, t, labels, radius)
    blocks = []
    for i in range(0, len(pairs), 3200):
        a, b = t[pairs[i : i + 3200]].transpose(1, 0, 2)
        n, gap = axes(v[a], v[b])
        use = (gap > 1.0e-9) & (gap < radius)
        if not use.any():
            continue
        a, b, n, gap = [x[use] for x in (a, b, n, gap)]
        x = np.repeat(a, 3, axis=1)
        y = np.tile(b, (1, 3))
        direction = np.einsum("ni,nki->nk", n, v[x] - v[y])
        margin = np.minimum(minimum, gap * 0.78)
        # Work in millimetres for numerical stability.
        J = np.einsum("ni,nkip->nkp", n, displacement[x] - displacement[y])
        blocks.append(
            (
                J.reshape(-1, J.shape[-1]) * 1.0e3,
                (margin[:, None] - direction).ravel() * 1.0e3,
            )
        )
    if not blocks:
        return np.empty((0, displacement.shape[-1])), np.empty(0)
    mat, rhs = zip(*blocks)
    return np.vstack(mat), np.concatenate(rhs)


def project(x, A, J, d, tol=2.0e-6):
    """Project a quadratic step onto the intersection with accumulated violated planes."""
    if len(J) != len(d) or A.shape != (len(x), len(x)):
        raise ValueError("Shape mismatch")
    y = x.copy()
    if not len(d):
        return y
    # Whitening keeps the objective well scaled when the observation strengths differ.
    inverse = np.linalg.inv(np.linalg.cholesky(A).T)
    included = np.zeros(len(d), bool)
    z = np.zeros_like(x)
    for _ in range(32):
        violation = d - J @ y
        if violation.max() <= tol:
            return y
        threshold = max(violation.max() * 0.42, tol)
        add = np.flatnonzero((violation > threshold) & ~included)
        if len(add) > 24:
            add = add[np.argpartition(-violation[add], 23)[:24]]
        if not len(add):
            raise ValueError("Infeasible contact constraints")
        included[add] = True
        B = J[included] @ inverse
        c = d[included] - J[included] @ x
        scale = 1.0 / np.maximum(np.linalg.norm(B, axis=1), 1.0e-8)
        B *= scale[:, None]
        c *= scale
        sol = minimize(
            lambda u: (0.5 * (u @ u), u),
            z,
            method="SLSQP",
            jac=True,
            constraints=dict(type="ineq", fun=lambda u: B @ u - c, jac=lambda u: B),
            options=dict(ftol=1.0e-10, maxiter=96),
        )
        z = sol.x
        y = x + inverse @ z
        if not np.isfinite(y).all():
            raise ValueError("Invalid contact projection")
    raise ValueError("Too many active constraints")
