"""An intrinsic deformation graph, with one small rigid motion per patch.

Connected subsets of a 3D grid cell have separate nodes. Work in units of
one cell so a rescaling of the scene cannot change any stiffness. Neighbor
motions must agree at the midpoint and vary smoothly. Interpolate the solved
twists through mesh edges, never through an air gap between surfaces.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, LinearOperator
from depth.shell.surface import average
from depth.shell.fairing import smooth, iterations


@dataclass
class Patches:
    labels: np.ndarray
    centers: np.ndarray
    area: np.ndarray
    i: np.ndarray
    j: np.ndarray
    weight: np.ndarray
    size: float


def partition(v, t, size):
    """Contract each connected piece without adding a single adjacency."""
    if size <= 0 or not len(t) or not np.isfinite(v).all():
        raise ValueError("Invalid graph scale or coordinates")
    p = np.asarray(v, dtype="d")
    cell = np.floor(np.round((p - p.min(0)) / size, 6)).astype("i")
    a, b, c = p[t.T]
    areas = np.linalg.norm(np.cross(a - b, a - c), axis=1) / (6.0 * size * size)
    mass = sum(np.bincount(k, weights=areas, minlength=len(p)) for k in t.T)
    if not np.all(mass > 0.0):
        raise ValueError("Orphan patch vertex")
    i, j = t.ravel(), np.roll(t, -1, axis=1).ravel()
    local = np.all(cell[i] == cell[j], axis=1)
    g = sparse.csr_matrix(
        (np.ones(int(local.sum()), "B"), (i[local], j[local])), shape=(len(p), len(p))
    )
    count, labels = connected_components(g, directed=False)
    area = np.bincount(labels, weights=mass)
    centers = np.column_stack(
        [np.bincount(labels, weights=mass * q) / area for q in p.T]
    )
    # Estimate the shared edge length by summing crossing samples times
    # their dual width. Include the two directed edges of interior triangles.
    i, j = i[~local], j[~local]
    s = labels[i]
    r = labels[j]
    scale = np.sqrt((mass[i] + mass[j]) * 0.5)
    links = sparse.csr_matrix(
        (scale, (np.minimum(s, r), np.maximum(s, r))), shape=(count, count)
    ).tocoo()
    i, j = links.row, links.col
    width = np.minimum(links.data * 0.25, np.sqrt(np.minimum(area[i], area[j])))
    return Patches(labels, centers, area, i, j, width, float(size))


def skew(x):
    """Matrix taking v to x cross v."""
    mat = np.zeros((*x.shape[:-1], 3, 3), x.dtype)
    i, j = [0, 1, 2], [1, 2, 0]
    mat[..., i, j] = -x[..., [2, 0, 1]]
    mat[..., j, i] = x[..., [2, 0, 1]]
    return mat


def coupling(part, stiffness, bending):
    """Sparse differences. A common rotation and translation are exact nulls."""
    if stiffness < 0 or bending < 0:
        raise ValueError("Negative stiffness")
    i, j = part.i, part.j
    d = (part.centers[j] - part.centers[i]) / (2 * part.size)
    rows = np.arange(6 * len(i), dtype="i").reshape(-1, 6)
    cols = np.arange(6, dtype="i")[None, :]
    u = 6 * i[:, None] + cols
    v = 6 * j[:, None] + cols
    w = np.sqrt(stiffness * part.weight)[:, None]
    diag = w * np.r_[np.ones(3), np.full(3, bending)]
    rot = -skew(d) * w[:, :, None]
    values = np.concatenate((diag, -diag, rot.reshape(-1, 9), rot.reshape(-1, 9)), 1)
    spin = rows[:, :3].repeat(3, axis=1)
    r = np.concatenate((rows, rows, spin, spin), 1)
    c = np.concatenate((u, v, np.tile(u[:, 3:], (1, 3)), np.tile(v[:, 3:], (1, 3))), 1)
    K = sparse.csr_matrix(
        (values.ravel(), (r.ravel(), c.ravel())),
        shape=(rows.size, len(part.centers) * 6),
    )
    K.eliminate_zeros()
    return K


def attach(part, c, q, tri, uv):
    bar = np.column_stack([1.0 - uv.sum(1), uv])
    label = part.labels[tri[np.arange(len(tri)), np.argmax(bar, axis=1)]]
    point = c.unproject(q)
    return label, (point - part.centers[label]) / part.size


def motion_jacobian(q, axis):
    """Rate of one projected coordinate for a twist about a patch center."""
    return np.concatenate([axis, np.cross(q, axis)], axis=1)


class System:
    def __init__(self, part):
        self.part = part
        n = len(part.centers)
        self.data = np.zeros((n, 6, 6))
        self.rhs = np.zeros((n, 6))
        self.samples = 0
        self.residual = 0.0

    def add(self, ids, rows, target, weight):
        """Add scalar observations in local coordinates to the block diagonal."""
        use = weight > 0
        if not np.any(use):
            return
        idx = ids[use]
        q = rows[use]
        y = target[use]
        w = weight[use]
        if not (np.isfinite(w).all() and np.isfinite(q).all() and np.isfinite(y).all()):
            raise ValueError("Non-finite observation")
        n = len(self.data)
        first = q * w[:, None]
        for i in range(6):
            self.rhs[:, i] += np.bincount(idx, weights=first[:, i] * y, minlength=n)
            for j in range(i, 6):
                col = np.bincount(idx, weights=first[:, i] * q[:, j], minlength=n)
                self.data[:, i, j] += col
                if i != j:
                    self.data[:, j, i] += col
        self.samples += len(idx)
        self.residual += float(np.sum(w * y**2))

    def solve(self, *, stiffness, bending, damping, steps=80, tol=0.0003):
        part = self.part
        if damping <= 0 or steps < 1 or tol <= 0:
            raise ValueError("Invalid solve parameters")
        if not np.any(self.rhs):
            return np.zeros_like(self.rhs), dict(iterations=0, ratio=0.0)
        H = self.data.copy()
        H[:, range(6), range(6)] += damping * part.area[:, None]
        K = coupling(part, stiffness, bending)
        KT = K.T.tocsr()
        diag = H.copy()
        diag[:, range(6), range(6)] += np.asarray(KT.power(2).sum(1)).reshape(-1, 6)
        pre = np.linalg.inv(diag)

        def mv(a, p):
            return np.einsum("ijk,ik->ij", a, p.reshape(-1, 6)).ravel()

        def mul(x):
            return mv(H, x) + KT @ (K @ x)

        s = (self.rhs.size,) * 2
        nsteps = 0

        def count(_):
            nonlocal nsteps
            nsteps += 1

        rhs = self.rhs.ravel()
        x, status = cg(
            LinearOperator(s, matvec=mul, dtype=float),
            rhs,
            M=LinearOperator(s, matvec=lambda p: mv(pre, p), dtype=float),
            rtol=tol,
            atol=0.0,
            maxiter=steps,
            callback=count,
        )
        ratio = np.linalg.norm(mul(x) - rhs) / np.linalg.norm(rhs)
        if status < 0 or not np.isfinite(x).all() or not ratio < 1.0:
            raise ValueError("No descent in projected motion solve")
        return x.reshape(-1, 6), dict(
            iterations=nsteps, ratio=float(ratio), converged=status == 0
        )


def interpolate(v, t, part, x, blend):
    """Blend rigid velocities, so identical rigid motions cannot shrink a mesh."""
    if blend < 0:
        raise ValueError("Invalid blending width")
    origin = np.mean(part.centers, axis=0)
    offset = (part.centers - origin) / part.size
    w = x[:, 3:]
    u = x[:, :3] - np.cross(w, offset)
    coeff = np.column_stack([u, w])[part.labels]
    if blend > 0:
        k = iterations(v, t, part.size * blend)
        coeff = smooth(average(t, len(v)), coeff.astype("f"), k)
    return (part.size * coeff[:, :3] + np.cross(coeff[:, 3:], v - origin)).astype(
        v.dtype
    )
