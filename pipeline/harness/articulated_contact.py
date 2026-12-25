"""Shared pose corrections subject to sampled contact inequalities.

Each linear cut names a sparse combination of material vertices, a direction
and a combination of animation controls. The solver works in the dual so the
number of pose samples need not multiply the size of the spatial factor.
A separating plane for a triangle pair is local. Recheck the real geometry.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.linalg import cholesky
from scipy.optimize import minimize
from scipy.sparse.linalg import splu
from harness.separation import axes


@dataclass
class Cuts:
    operator: sparse.csr_matrix
    directions: np.ndarray
    poses: np.ndarray
    floor: np.ndarray

    def __post_init__(self):
        n = len(self.floor)
        if (
            self.floor.shape != (n,)
            or not n
            or self.operator.shape[0] != n
            or self.poses.shape[0] != n
            or self.poses.ndim != 2
            or self.directions.shape != (n, 3)
            or not all(
                np.isfinite(a).all()
                for a in (self.floor, self.poses, self.directions, self.operator.data)
            )
            or not np.allclose(
                np.linalg.norm(self.directions, axis=1), 1.0, atol=1.0e-5
            )
        ):
            raise ValueError("Check pose-plane dimensions and units")

    @classmethod
    def stack(cls, items):
        if not items:
            raise ValueError("Missing constraints")
        return cls(
            sparse.vstack([q.operator for q in items], format="csr"),
            np.vstack([q.directions for q in items]),
            np.vstack([q.poses for q in items]),
            np.concatenate([q.floor for q in items]),
        )

    def evaluate(self, solution):
        if solution.shape != (self.poses.shape[1], self.operator.shape[1], 3):
            raise ValueError("Check controls and vertex count")
        return np.sum(
            [
                ((self.operator @ solution[:, :, j].T) * self.poses).sum(1)
                * self.directions[:, j]
                for j in range(3)
            ],
            axis=0,
        )


def separation(ref, now, left, right, *, margin=0.06, iterations=9):
    """Transport a separating axis until the last clear sample on the segment.

    A pair that started in contact is rejected. This function only constructs
    candidate cuts and does not certify continuous motion.
    """
    if (
        ref.shape != now.shape
        or ref.ndim != 2
        or ref.shape[1] != 3
        or left.shape != right.shape
        or left.ndim != 2
        or left.shape[1] != 3
        or not 0 < margin <= 1
        or not 0 <= iterations <= 20
    ):
        raise ValueError("Check contact geometry")
    a, b = ref[left], ref[right]
    u, v = now[left], now[right]
    n, dist = axes(a, b)
    if np.any(dist <= 1.0e-8):
        raise ValueError("Require a clear parent pose")
    lo = np.zeros(len(n))
    hi = np.ones(len(n))
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        s = mid[:, None, None]
        d, gap = axes(a + s * (u - a), b + s * (v - b))
        ok = gap > 1.0e-5
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
        n[ok] = d[ok]
    return n, np.minimum(margin, dist * 0.7)


def witnesses(
    ref,
    current,
    control,
    tri,
    pairs,
    operator,
    *,
    margin=0.06,
    iterations=9,
    all_pairs=False
):
    """Lower bounds are on corrections relative to the supplied current pose."""
    if (
        len(operator.indptr) != len(ref) + 1
        or control.ndim != 1
        or not len(pairs)
        or pairs.shape[1:] != (2,)
        or np.min(pairs) < 0
        or np.max(pairs) >= len(tri)
    ):
        raise ValueError("Check cut provenance")
    left, right = tri[pairs].transpose(1, 0, 2)
    n, m = separation(ref, current, left, right, margin=margin, iterations=iterations)
    if all_pairs:
        i = np.repeat(left, 3, axis=1).ravel()
        j = np.tile(right, (1, 3)).ravel()
        n = np.repeat(n, 9, axis=0)
        m = np.repeat(m, 9)
    else:
        ii = np.arange(len(n))
        i = left[ii, np.argmin(np.einsum("ni,nki->nk", n, current[left]), axis=1)]
        j = right[ii, np.argmax(np.einsum("ni,nki->nk", n, current[right]), axis=1)]
    op = (operator[i] - operator[j]).tocsr()
    gap = np.einsum("ni,ni->n", n, current[i] - current[j])
    if np.any((np.diff(op.indptr) == 0) & (m > gap)):
        raise ValueError("Both colliders are fixed")
    return Cuts(op, n, np.broadcast_to(control, (len(i), len(control))), m - gap)


def material_kernel(positions, tri, active, *, smooth=5.0, bend=1.0):
    if (
        positions.shape != (len(active), 3)
        or tri.shape[1:] != (3,)
        or not np.isfinite(positions).all()
        or not 0 <= smooth <= 200.0
        or not 0 <= bend <= 10.0
        or not np.isfinite(active).all()
        or np.any(active < 0.0)
        or np.any(active > 1.0)
    ):
        raise ValueError("Check material regularizer")
    n = len(positions)
    e = np.unique(
        np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0
    )
    d = np.linalg.norm(positions[e[:, 0]] - positions[e[:, 1]], axis=1)
    g = sparse.csr_matrix(
        (
            np.tile([1.0, -1.0], len(e)) / np.repeat(np.clip(d, 0.8, 8.0), 2),
            (np.arange(len(e)).repeat(2), e.ravel()),
        ),
        shape=(len(e), n),
    )
    lap = g.T @ g
    A = sparse.eye(n) + smooth * lap + bend * (lap @ lap)
    inv = splu(A.tocsc()).solve(np.eye(n))
    return active[:, None] * inv * active[None, :]


def restrict(cuts, precision, spatial, *, slack=1.0e-5, maxiter=96, tolerance=1.0e-8):
    """Minimum smooth correction with a quadratic penalty for unresolved cuts."""
    n, c = cuts.poses.shape
    m = cuts.operator.shape[1]
    if (
        precision.shape != (c, c)
        or spatial.shape != (m, m)
        or not 0 < slack <= 0.1
        or not np.isfinite(spatial).all()
        or not np.isfinite(precision).all()
        or maxiter < 1
    ):
        raise ValueError("Check projection weights")
    U = np.linalg.inv(cholesky(precision, lower=False))
    F = cuts.poses @ U
    ix = np.unique(cuts.operator.indices)
    G = spatial[np.ix_(ix, ix)]
    B = cuts.operator[:, ix]
    B.eliminate_zeros()
    spatial_sq = np.array(B.multiply(B @ G).sum(1)).ravel()
    weight = spatial_sq * np.einsum("ij,ij->i", F, F)
    if np.any((weight < 1.0e-14) & (cuts.floor > 1.0e-8)):
        raise ValueError("No control for active cut")
    a = 1.0 / np.sqrt(np.maximum(weight, 1.0e-12))
    N = cuts.directions * a[:, None]
    rhs = cuts.floor * a

    # Compute the control and spatial kernels separately. No dense matrix
    # over all constraints or all control-by-vertex products.
    def back(lam):
        X = (lam[:, None, None] * N[:, :, None] * F[:, None, :]).reshape(n, -1)
        return B.T @ X

    def forward(y):
        z = (B @ y).reshape(n, 3, c)
        return np.einsum("nij,ni,nj->n", z, N, F)

    def energy(x):
        val = forward(G @ back(x)) + slack * x
        return float(x @ (0.5 * val - rhs)), val - rhs

    result = minimize(
        energy,
        np.zeros(n),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * n,
        options=dict(maxiter=maxiter, gtol=tolerance, ftol=1.0e-13, maxcor=8),
    )
    if not np.isfinite(result.x).all():
        raise ValueError("Nonfinite projection")
    update = (spatial[:, ix] @ back(result.x)).reshape(m, 3, c) @ U.T
    update = update.transpose(2, 0, 1)
    short = np.maximum(0.0, cuts.floor - cuts.evaluate(update))
    return update, dict(
        n=n,
        active=int((result.x > 1.0e-9).sum()),
        vertices=len(ix),
        iterations=int(result.nit),
        status=int(result.status),
        peak=float(np.linalg.norm(update, axis=2).max()),
        shortfall=np.quantile(short, [0.5, 0.9, 0.99, 1.0]).tolist(),
    )
