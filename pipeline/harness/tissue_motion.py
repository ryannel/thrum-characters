"""Bound the local distortion introduced by a change in tissue response."""

import numpy as np
from scipy import sparse
from harness.elastic import jacobian, stretches
from harness.lid_motion import Planes


class Tangents:
    """Map a cage displacement to two directional derivatives per evaluated face.

    If the largest singular value of the *change* is at most r < 1 on a
    triangle, every unit tangent ends up with length in [1-r,1+r].
    This is relative to the parent in its current pose. It also limits
    large rotations and does not excuse a defect already in the parent.
    """

    def __init__(self, current, tri, operator):
        if (
            len(current) != operator.shape[0]
            or current.ndim != 2
            or current.shape[1] != 3
            or not np.isfinite(current).all()
            or tri.ndim != 2
            or tri.shape[1] != 3
            or not tri.size
            or tri.dtype.kind not in "ui"
            or tri.min() < 0
            or tri.max() >= len(current)
        ):
            raise ValueError("Check evaluated surface")
        J, self.area = jacobian(current, tri)
        self.G = (J @ operator).tocsr()
        self.G.eliminate_zeros()
        if not np.isfinite(self.G.data).all():
            raise ValueError("Bad stencil")
        self.tri = tri
        self.n = operator.shape[1]

    def energy(self, minimum=0.0):
        if not 0 <= minimum <= 100:
            raise ValueError("Invalid area scale")
        weights = np.repeat(np.maximum(minimum, self.area), 2)
        return self.G.T @ sparse.diags(weights) @ self.G

    def change(self, d):
        if d.shape != (self.n, 3) or not np.isfinite(d).all():
            raise ValueError("Check displacement")
        x = self.G @ d
        a, b = x[::2], x[1::2]
        diag = np.sum(a * a, axis=1)
        off = np.sum(a * b, axis=1)
        second = np.sum(b * b, axis=1)
        return np.sqrt(0.5 * (diag + second + np.hypot(diag - second, 2 * off)))

    def support(self, d, limit, maximum=128):
        """Separate the largest singular direction on each overstretched face."""
        if not 0 < limit < 1 or maximum < 1:
            raise ValueError("Invalid bound")
        speed = self.change(d)
        ix = np.flatnonzero(speed > limit)
        if len(ix) > maximum:
            ix = ix[np.argsort(-speed[ix], kind="stable")[:maximum]]
        if not len(ix):
            return
        g = self.G[np.column_stack((2 * ix, 2 * ix + 1)).ravel()]
        u, s, vt = np.linalg.svd((g @ d).reshape(-1, 2, 3), full_matrices=False)
        op = g[::2].multiply(u[:, 0, 0, None]) + g[1::2].multiply(u[:, 1, 0, None])
        a = Planes(self.n).matrix(op, vt[:, 0, :])
        if not np.allclose(a @ d.ravel(), speed[ix], rtol=1.0e-7, atol=1.0e-8):
            raise ValueError("Inconsistent support")
        return a, np.full(len(ix), limit)
