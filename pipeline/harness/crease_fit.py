"""Fit animated material relief to the measured turn across a fold.

A vertex moves along its own posed normal. Differentiate the cross products
making up the vertex normals and the interpolation of the visible triangles.
Freeze visibility and barycentric coordinates for one linear solve. Evaluate
the result on the actual mesh afterwards. World and texture lengths in mm.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.ndimage import binary_dilation
from inspection.projection import unit


def bilinear(xy, size):
    """Sample a regular map at continuous texel centres, dropping outside rows."""
    w, h = size
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all() or min(size) < 2:
        raise ValueError("Check texture coordinates")
    lo = np.floor(xy).astype(np.int64)
    x, y = lo.T
    u, v = (xy - lo).T
    ids = x + w * y
    cols = np.c_[ids, ids + 1, ids + w, ids + w + 1]
    weights = np.c_[(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v]
    keep = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
    A = sparse.csr_matrix(
        (
            weights[keep].ravel(),
            (np.arange(len(x))[keep].repeat(4), cols[keep].ravel()),
        ),
        shape=(len(x), w * h),
    )
    A.eliminate_zeros()
    return A


def normal_operator(v, tri):
    """Return area weighted unit normals and dN/dh, one matrix per component."""
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or tri.ndim != 2
        or tri.shape[1] != 3
        or not len(tri)
    ):
        raise ValueError("Expected a triangle patch")
    n = len(v)
    p = v[tri].astype(float)
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    S = np.column_stack(
        [np.bincount(tri.ravel(), a.repeat(3), minlength=n) for a in cross.T]
    )
    length = np.linalg.norm(S, axis=1)
    N = unit(S)
    grad = np.cross(N[tri], np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1))
    # For a triangle (a,b,c), dC/dh_a = N_a cross (b-c). Accumulate
    # each partial at the three incident vertices. Normalize at the end.
    inc = sparse.csr_matrix(
        (np.ones(tri.size), (tri.ravel(), np.repeat(np.arange(len(tri)), 3))),
        shape=(n, len(tri)),
    )
    jac = []
    for row in np.moveaxis(grad, 2, 0):
        deriv = sparse.csr_matrix(
            (row.ravel(), tri.ravel(), np.arange(0, tri.size + 1, 3)),
            shape=(len(tri), n),
        )
        jac.append(inc @ deriv)
    along = sum(sparse.diags(q) @ J for J, q in zip(jac, N.T, strict=True))
    scale = sparse.diags(1.0 / np.maximum(1.0e-10, length))
    jac = [scale @ (J - sparse.diags(q) @ along) for J, q in zip(jac, N.T, strict=True)]
    return N, jac


def raster_weights(screen, tri, n, xy):
    """Bilinear pixel footprints on the visible triangles."""
    w, h = screen.hit.shape[::-1]
    B = bilinear(xy, (w, h)).tocoo()
    hit = screen.hit.ravel()[B.col]
    if np.any(hit < 0) or not np.allclose(np.asarray(B.sum(axis=1)).ravel(), 1.0):
        raise ValueError("Fold samples outside visible geometry")
    b = screen.bary.reshape(-1, 2)[B.col]
    weights = np.c_[1.0 - b.sum(1), b]
    return sparse.csr_matrix(
        ((B.data[:, None] * weights).ravel(), (B.row.repeat(3), tri[hit].ravel())),
        shape=(len(xy), n),
    )


def derivative(v, tri, screen, R, pts, step):
    """Angle differential along each measurement axis in radians per mm."""
    if pts.shape != (len(pts), 6) or not len(pts) or step <= 0.0:
        raise ValueError("Check tracks and scale")
    N, dN = normal_operator(v, tri)
    axis = pts[:, 2, None] * R[0] - pts[:, 3, None] * R[1]
    delta = pts[:, 2:4] * (1.3 * pts[:, 5, None] / step)

    def row(xy):
        S = raster_weights(screen, tri, len(v), xy)
        normals = S @ N
        h = np.sum(axis * normals, 1)
        z = normals @ R[2]
        if np.any(z < 0.13):
            raise ValueError("Grazing angle in derivative")
        g = (axis * z[:, None] - R[2] * h[:, None]) / (z * z + h * h)[:, None]
        return sum(sparse.diags(c) @ (S @ d) for c, d in zip(g.T, dN, strict=True))

    return (row(pts[:, :2] - delta) - row(pts[:, :2] + delta)).tocsr()


def directions_to_texture(v, tri, screen, R, pts, step, uv, gain, size):
    if (
        uv.shape != (len(v), 3)
        or gain.shape != (len(v),)
        or not np.all((gain >= 0) & (gain <= 1.0001))
    ):
        raise ValueError("Check skin material coordinates")
    J = derivative(v, tri, screen, R, pts, step)
    used = np.unique(J.indices)
    xy = uv[used, :2] * [size[0], -size[1]] + [-0.5, size[1] - 0.5]
    H = bilinear(xy, size)
    return J[:, used] @ sparse.diags(gain[used]) @ H


def solve(system, size, *, smooth=0.52, weight=0.14, limit=0.24, steps=170, prior=None):
    """One regularized height field, shared across every fitting camera."""
    w, h = size
    if not system or min(size) < 4 or min(smooth, weight, limit) <= 0.0 or steps < 1:
        raise ValueError("Check texture solve")
    A = sparse.vstack([row[0] for row in system], format="csr")
    b = np.concatenate([row[1] for row in system])
    if (
        A.shape != (len(b), w * h)
        or not np.isfinite(b).all()
        or not np.isfinite(A.data).all()
    ):
        raise ValueError("Bad line equations")
    A.eliminate_zeros()
    if prior is None:
        base = np.zeros((h, w))
    else:
        base = np.asarray(prior, float)
        if base.shape != (h, w) or not np.isfinite(base).all():
            raise ValueError("Check prior")
    footprint = abs(base) > 0.001
    footprint.ravel()[A.indices] = True
    footprint = binary_dilation(footprint, iterations=6 if prior is None else 7)
    if (
        footprint[0].any()
        or footprint[-1].any()
        or footprint[:, 0].any()
        or footprint[:, -1].any()
    ):
        raise ValueError("Chart has insufficient padding")
    ids = np.flatnonzero(footprint)
    if not len(ids):
        raise ValueError("No visible fold support")
    A = A[:, ids].tocsr()
    # Zero boundary outside a padded local chart eliminates unconstrained offsets.
    neighbours = ids[:, None] + np.array([0, 1, -1, w, -w])
    L = sparse.csr_matrix(
        (
            np.tile([4.0, -1.0, -1.0, -1.0, -1.0], len(ids)),
            (np.arange(len(ids)).repeat(5), neighbours.ravel()),
        ),
        shape=(len(ids), w * h),
    )[:, ids]
    H = A.T @ A + smooth**2 * (L.T @ L) + weight**2 * sparse.eye(len(ids), format="csr")
    start = base.ravel()[ids]
    x, info = cg(
        H,
        A.T @ (b - A @ start),
        rtol=1.0e-6 if prior is None else 1.0e-5,
        atol=1.0e-10,
        M=sparse.diags(1.0 / H.diagonal()),
        maxiter=steps,
    )
    if info < 0 or not np.isfinite(x).all():
        raise ValueError("Unstable crease fit")
    field = base.copy()
    field.ravel()[ids] += x
    field = (limit * np.tanh(field / limit)).astype("f")
    x = field.ravel()[ids]

    def rms(u):
        return float(np.rad2deg(np.sqrt(np.mean(u**2))))

    stats = dict(
        rows=len(b),
        unknowns=len(ids),
        cg=int(info),
        initial=rms(b),
        prior=rms(A @ start - b),
        linear=rms(A @ x - b),
        peak=float(np.max(abs(x))),
        significant=int(np.sum(abs(x) > 0.01)),
    )
    return field, stats
