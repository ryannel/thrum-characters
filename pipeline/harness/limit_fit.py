"""Compensate Catmull–Clark shrinkage on a closed, moving quad control mesh.

The same operation runs as a small linear iteration on the posed mesh in
Blender. No frame-specific corrections or dense matrix inverses are needed.
"""

import numpy as np
from scipy import sparse
from base import catmull, triangles
from harness.elastic import limit_operator
from harness.lingual_volume import closed


class Limit:
    def __init__(self, n, quads, level=2):
        f = np.asarray(quads)
        if (
            f.ndim != 2
            or f.shape[1] != 4
            or f.dtype.kind not in "ui"
            or not 4 <= n <= 100000
            or len(f) == 0
            or not 1 <= level <= 4
            or len(f) * 4**level > 1_000_000
            or np.any(np.diff(np.sort(f, axis=1), axis=1) == 0)
        ):
            raise ValueError("Check closed quad topology and density")
        closed(triangles(f), n)
        self.L = limit_operator(f, n)
        if not np.allclose(self.L.sum(1), 1.0):
            raise ValueError("Incomplete stencil")
        self.n = n
        self.level = level
        self.quads = f.copy()
        resolution = sparse.eye(n, format="csr")
        for _ in range(level):
            S, f = catmull(resolution.shape[0], f)
            resolution = S @ resolution
        self.surface = limit_operator(f, resolution.shape[0]) @ resolution
        self.faces = f
        self.tri = triangles(f)

    def fitted(self, x, iterations=4):
        """Refine the cage so its limit positions approach the original sites."""
        if (
            x.shape != (self.n, 3)
            or not np.isfinite(x).all()
            or not isinstance(iterations, int)
            or not 0 <= iterations <= 12
        ):
            raise ValueError("Invalid material sites or iteration count")
        p = x.astype(float)
        for _ in range(iterations):
            p += x - self.L @ p
        return p

    def apply(self, x, amount=0.5, iterations=4):
        k = np.asarray(amount, dtype=float)
        if (
            k.shape not in [(), (self.n,), (self.n, 3)]
            or not np.isfinite(k).all()
            or np.any((k < 0) | (k > 1))
        ):
            raise ValueError("Weights must be fractions")
        p = self.fitted(x, iterations)
        if k.ndim == 1:
            k = k[:, None]
        return self.surface @ (x + k * (p - x))


def material_points(surface, original):
    """Sample actual coarse triangles at grid vertices of their child quads.

    Catmull–Clark generates an ordered 2×2 patch per quad per step. Recover
    its parameter coordinates using plain subdivision on a unit square.
    Interpolate on the drawn diagonal, rather than a bilinear surface between
    four possibly noncoplanar corners.
    """
    t = np.asarray(original)
    if t.shape != (len(surface.quads) * 2, 3) or t.dtype.kind not in "ui":
        raise ValueError("Check original triangles")
    existing = {tuple(sorted(f)) for f in t}
    if len(existing) != len(t):
        raise ValueError("Duplicate face")
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]], float)
    faces = np.array([[0, 1, 2, 3]])
    for _ in range(surface.level):
        matrix, faces = catmull(len(unit), faces, smooth=False)
        unit = matrix @ unit
    u, v = unit[faces.ravel()].T
    # The local subdivision restarts at each child corner, preserving order.
    cross02 = np.c_[
        1.0 - np.maximum(u, v),
        np.maximum(u - v, 0),
        np.minimum(u, v),
        np.maximum(v - u, 0),
    ]
    cross13 = np.c_[
        np.maximum(1.0 - u - v, 0),
        np.minimum(u, 1.0 - v),
        np.maximum(u + v - 1.0, 0),
        np.minimum(v, 1.0 - u),
    ]
    blocks = []
    for q in surface.quads:
        a, b, c, d = q

        def tri(*idx):
            return tuple(sorted(idx))

        if tri(a, b, c) in existing and tri(c, d, a) in existing:
            w = cross02
        elif tri(a, b, d) in existing and tri(b, c, d) in existing:
            w = cross13
        else:
            raise ValueError("No matching rendered split")
        blocks.append(w)
    data = np.vstack(blocks)
    i = np.repeat(surface.faces.ravel(), 4)
    j = surface.quads.repeat(len(u), axis=0).ravel()
    x = sparse.csr_matrix((data.ravel(), (i, j)), shape=surface.surface.shape)
    x.eliminate_zeros()
    result = sparse.diags(1.0 / np.asarray(x.sum(1)).reshape(-1)) @ x
    if (
        np.max(np.diff(result.indptr)) > 3
        or not np.allclose(result.sum(1), 1.0)
        or (result[: surface.n] - sparse.eye(surface.n)).nnz
    ):
        raise ValueError("Grid sites do not match the cage")
    return result
