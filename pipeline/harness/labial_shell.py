"""Soft tissue between the lip surface and the inner wall.

A neutral material chart acts as a rest shape for both lip sides. Lengths
are in millimetres. This is a reduced constraint for rig construction and
inspection, not a medical model or a runtime pressure simulation.
"""

from harness.surface_response import gradient
import numpy as np
from base import triangles
from harness.lid_motion import Planes
from scipy import sparse


def unit(u):
    return u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1.0e-10)


def magnitude(v):
    return np.linalg.norm(v, axis=-1)


def intersect(orig, direction, t, p):
    """First forward lining hit and material weights. An infinite distance is
    a miss. Never replace a missing inner wall with the last hit in the throat.
    """
    if (
        orig.shape != direction.shape
        or orig.ndim != 2
        or orig.shape[1] != 3
        or t.ndim != 2
        or t.shape[1] != 3
        or t.dtype.kind not in "ui"
        or not len(t)
        or t.min() < 0
        or t.max() >= len(p)
        or not np.isfinite(orig + direction).all()
        or not np.isfinite(p).all()
        or not np.allclose(magnitude(direction), 1.0)
    ):
        raise ValueError("Check lining rays")
    a, b, c = p[t].transpose(1, 0, 2)
    s = b - a
    l = c - a
    h = np.cross(direction[:, None], l)
    det = np.einsum("ijk,jk->ij", h, s)
    div = 1 / np.where(abs(det) < 1.0e-7, 1.0, det)
    u = orig[:, None] - a
    f = np.sum(h * u, 2) * div
    r = np.cross(u, s)
    g = np.sum(direction[:, None] * r, 2) * div
    w = np.sum(l * r, 2) * div
    where = (
        (w > 0.3)
        & (abs(det) > 1.0e-7)
        & (f >= -1.0e-7)
        & (g >= -1.0e-7)
        & (f + g <= 1.0000001)
    )
    w = np.where(where, w, np.inf)
    ix = w.argmin(1)
    kk = np.arange(len(orig))
    b, c = f[kk, ix], g[kk, ix]
    return w[kk, ix], t[ix], np.c_[1 - b - c, b, c]


class Band:
    """The two sides of the canonical template share their midline.
    Deduplicate it in aggregate scores. Fitting gives both halves equal weight.
    """

    def __init__(self, B, q, wall, L, v):
        if (
            B.shape != (2, 11, 20)
            or B.dtype.kind not in "iu"
            or B.min() < 0
            or B.max() >= len(v)
            or v.shape != (len(v), 3)
            or not np.isfinite(v).all()
            or q.ndim != 2
            or q.shape[1] != 4
            or q.dtype.kind not in "iu"
            or not len(q)
            or q.min() < 0
            or q.max() >= len(v)
            or wall.shape != (len(q),)
            or wall.dtype != bool
            or not wall.any()
            or not sparse.issparse(L)
            or L.shape != (len(v), len(v))
            or not np.isfinite(L.data).all()
        ):
            raise ValueError("Check neutral lip chart")
        self.L = L
        self.q = q
        b = self.b = B[:, 4:10]
        mask = np.isin(q, B[:, :3]).all(1) | wall
        inner = triangles(q[mask])
        P = L @ v
        Y = self.area(P, B)
        if np.min(magnitude(Y)) < 0.0001:
            raise ValueError("Degenerate lip chart")
        self.N = unit(Y)
        orig = P[b.ravel()]
        d, tri, bary = intersect(orig, -self.N, inner, P)
        idx = self.idx = np.flatnonzero((d > 1.5) & (d < 16))
        if len(idx) < 0.70 * len(d):
            raise ValueError("Too few reliable lining hits")
        self.full = d
        self.T = d[idx]
        self.A = magnitude(Y)[idx]
        self.col = np.indices(b.shape)[2].ravel()[idx]
        self.row = 4 + np.indices(b.shape)[1].ravel()[idx]
        self.ring = B
        self.U = tri[idx]
        self.H = bary[idx]
        self.outer = b.ravel()[idx]
        self.S = L[self.outer] - sum(
            L[a].multiply(w[:, None]) for a, w in zip(self.U.T, self.H.T)
        )
        self.S = self.S.tocsr()
        self.S.eliminate_zeros()
        self.unique = np.zeros(len(idx), bool)
        self.unique[np.unique(self.outer, return_index=True)[1]] = True
        self.zones = {
            "upper": self.col <= 6,
            "lower": self.col >= 16,
            "corner": (self.col >= 8) & (self.col < 15),
        }

    def area(self, p, B):
        sm = p[B]
        return (
            np.cross(np.gradient(sm, axis=2), np.gradient(sm, axis=1))
            * np.array([-1, 1]).reshape(-1, 1, 1, 1)
        )[:, 4:10].reshape(-1, 3)

    def data(self, v):
        if v.shape != (self.L.shape[1], 3) or not np.isfinite(v).all():
            raise ValueError("Check pose correspondence")
        K = self.area(self.L @ v, self.ring)[self.idx]
        d = self.S @ v
        tau = np.sum(d * unit(K), axis=1)
        ext = magnitude(K) / self.A
        return tau, ext, unit(K), d

    def stats(self, v):
        """Thickness follows a material column along its changing outer normal.
        Its product with the signed local change in area is a volume proxy.
        """
        tau, ext, N, wall = self.data(v)
        length = tau / self.T
        result = {}
        for name, g in self.zones.items():
            take = g & self.unique
            if not np.any(take):
                raise ValueError("Missing sector")
            fields = dict(depth=tau, thickness=length, volume=ext * length, area=ext)
            result[name] = dict(
                sites=int(take.sum()),
                reversed=int((tau[take] <= 0.0).sum()),
                **{
                    k: np.percentile(x[take], [10, 50, 90]).tolist()
                    for k, x in fields.items()
                }
            )
        return result

    def constrain(self, v, mobile, delta, *, weight=5.0, floor=0.67, aim=0.95):
        if (
            not 0.1 <= weight <= 50
            or not 0.1 <= floor <= 1.0
            or not 0.1 <= aim <= 1.14
            or mobile.shape != (len(v),)
            or mobile.dtype != bool
            or delta.shape != v.shape
        ):
            raise ValueError("Check wall load")
        tau, ext, N, wall = self.data(v + delta)
        target = np.clip(aim / np.maximum(0.3, ext), floor, 1.14) * self.T
        gap = target - tau
        # smooth load over a small range, preserve a useful width under tangential stretch
        rows = Planes(mobile.sum())
        J = rows.matrix(self.S[:, mobile], N)
        w = weight * np.clip(0.65 + 0.9 * gap, 0.25, 1.0)
        rhs = J @ delta[mobile].ravel() + gap * 0.76
        return J.multiply(w[:, None]), rhs * w


def soft(
    sp, rest, current, mobile, delta, *, kshape=5.0, bend=3.0, elastic=3.0, cap=1.6
):
    """Least squares rows for the lip fold in its current arch frame,
    bounded principal stretches and smooth falloff across the cheek.
    Coordinates index displacement, interleaved by vertex.
    """
    if (
        not all(0 <= x < 100 for x in (kshape, bend, elastic))
        or not 1 <= cap <= 4.0
        or mobile.shape != (len(rest),)
        or mobile.dtype != bool
        or rest.shape != delta.shape
        or rest.shape != current.shape
        or not np.isfinite(rest + current + delta).all()
    ):
        raise ValueError("Check section constraint")
    B, L = sp.ring, sp.L
    P = L @ rest
    now = current + delta
    Q = L @ now
    n = len(L.indptr) - 1
    I = sparse.eye(n, format="csr")
    blocks = []
    ys = []

    def xyz(D, aim, coef):
        rhs = aim - D @ current
        w = np.broadcast_to(np.array(coef).reshape(-1, 1), rhs.shape)
        blocks.append(
            sparse.kron(D[:, mobile].multiply(w[:, 0:1]), sparse.eye(3), format="csr")
        )
        ys.append((w * rhs).ravel())

    # Circumferential tangent frames, cross sections remain upright.
    def yaw(v):
        p = v[B][:, :, :, [0, 2]]
        t = unit(np.gradient(p, axis=2))
        return unit(np.mean(t[:, 3:9], axis=1))

    u, v = yaw(P), yaw(Q)
    c = np.sum(u * v, axis=2)
    s = u[:, :, 0] * v[:, :, 1] - u[:, :, 1] * v[:, :, 0]

    def target(D, r=1.0):
        x, y, z = (D @ rest).reshape(2, -1, 20, 3).transpose(3, 0, 1, 2)
        return (
            np.stack(
                (c[:, None] * x - s[:, None] * z, y, s[:, None] * x + c[:, None] * z),
                axis=-1,
            ).reshape(-1, 3)
            * r
        )

    col = np.minimum(np.abs(np.arange(20) - 11.5) / 4.0, 1.0)
    # Align radial sections in the moving lip frame.
    D = L[B[:, 2:9].ravel()] - L[B[:, 1:8].ravel()]
    xyz(
        D,
        target(D, 0.87),
        np.broadcast_to(kshape * (0.15 + 0.85 * col), (2, 7, 20)).ravel(),
    )
    # Curvature relative to the neutral wet and dry margins.
    D = L[B[:, 2:10].ravel()] - 0.5 * (L[B[:, 1:9].ravel()] + L[B[:, 3:11].ravel()])
    xyz(
        D,
        target(D, 0.85),
        np.broadcast_to(bend * (0.35 + 0.65 * col), (2, 8, 20)).ravel(),
    )
    # General resistance to individual stretches and local over-compression
    q = sp.q
    mask = np.isin(q, B).any(1)
    t = triangles(q[mask])
    G = gradient(P, t) @ L
    a, b, c = np.linalg.svd((G @ now).reshape(-1, 2, 3), full_matrices=False)
    F = (a * np.clip(b, 0.77, cap)[:, None, :]) @ c
    xyz(G, F.reshape(-1, 3), elastic)
    # Spread displacement smoothly through unmeasured material
    edges = np.vstack([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    A = sparse.csr_matrix((np.ones(len(edges)), edges.T), shape=(n, n))
    A = A + A.T
    A.data[:] = 1.0
    D = I - sparse.diags(1.0 / np.maximum(1, A.sum(1).A.ravel())) @ A
    D = D[mobile]
    xyz(D, D @ current, bend * 1.1)
    return sparse.vstack(blocks), np.concatenate(ys)
