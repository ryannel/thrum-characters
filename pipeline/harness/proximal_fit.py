"""Preserve functional contact height when sculpting a different arch."""

import numpy as np
from scipy.optimize import lsq_linear
from .crown_chain import split
from inspection.proximal import Facing


class ProximalFit:
    """One local, bounded shape solve between two crowns.

    Cast opposing rays inside the projection of two independent teeth.
    Motion along the separating normal has an exact linear action on
    depth sampled at each first-hit triangle's barycentric coordinates.
    Rerasterize afterwards because the first triangle can change.
    """

    def __init__(self, p, t1, t2, *, up=(0.0, -1.0, 0.0)):
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or not np.isfinite(p).all()
            or any(
                t.ndim != 2
                or t.shape[1] != 3
                or not t.size
                or t.dtype.kind not in "iu"
                or t.min() < 0
                or t.max() >= len(p)
                for t in (t1, t2)
            )
        ):
            raise ValueError("Check dental mesh")
        i, j = np.unique(t1), np.unique(t2)
        if np.intersect1d(i, j).size:
            raise ValueError("Need independent crowns")
        n, d = split(p[i], p[j])
        if d < 0.025:
            raise ValueError("Check original clearance")
        f = Facing.locate(p[i], p[j], n, up=up)
        q = f.local(p)
        H = min(np.ptp(q[k, 1]) for k in (i, j))
        if not 3.0 < H < 20.0:
            raise ValueError("Check crown units")
        self.f = f
        self.H = H
        self.ts = (t1, t2)
        self.scan = f.scan(p, t1, t2, step=0.048)
        self.p = p
        a = np.r_[i, j]
        side = np.ones(len(p))
        side[j] = -1
        self.y = q[:, 1] / H
        self.z = -side * q[:, 2]
        ids = a[(self.y[a] < 0.64) & (self.z[a] < 0.235 * H) & (self.z[a] > 0.0175)]
        if len(ids) < 2:
            raise ValueError("Not enough facing surface")
        self.ids = ids
        self.normal = side[ids, None] * n
        self.maximum = np.minimum(0.64, self.z[ids] - 0.0175)
        # Store only the vertices in this active pair. Row zero represents
        # any fixed point, including gum and non-facing parts of each crown.
        self.lookup = np.zeros(len(p), dtype=int)
        self.lookup[ids] = np.arange(1, len(ids) + 1)
        self.basis = np.vstack([np.zeros((1, len(ids))), np.eye(len(ids))])
        index = self.rows
        tri = np.vstack((t1, t2))
        edges = np.unique(
            np.sort(
                np.stack([tri.ravel(), np.roll(tri, 1, axis=1).ravel()], 1), axis=1
            ),
            axis=0,
        )
        edges = edges[np.isin(edges, ids).any(1)]
        m, n = edges.T
        length = np.linalg.norm(p[m] - p[n], axis=1)
        if np.min(length) < 1.0e-7:
            raise ValueError("Degenerate edge")
        G = (index(m) - index(n)) / length[:, None]
        L = (index(m) - index(n)).T @ G
        v = p[tri]
        U = v[:, 1:] - v[:, :1]
        if np.min(np.linalg.norm(np.cross(U[:, 0], U[:, 1]), axis=1)) < 1.0e-9:
            raise ValueError("Degenerate triangle")
        # A neighbour graph alone misses severely compressed thin triangles.
        # The in-plane displacement gradient penalizes these directly.
        grad = np.linalg.pinv(U) @ (index(tri[:, 1:]) - index(tri[:, :1]))
        grad = grad.reshape(-1, len(ids))
        self.grad = grad[abs(grad).max(1) > 0.0]
        self.reg = np.vstack(
            [np.eye(len(ids)) * 0.35, 0.30 * G, L * 0.11, 0.58 * self.grad]
        )

    def rows(self, ids):
        return self.basis[self.lookup[ids]]

    def solve(self, heights, *, width=0.026, bias=1.0, margin=0.065, soft=0.94):
        if not (
            0 < len(heights) <= 10
            and all(0.0 < v < 0.6 for v in heights)
            and 0.005 <= width <= 0.12
            and 0.01 <= bias <= 10
            and 0.035 <= margin <= 0.5
            and 0 <= soft <= 1
        ):
            raise ValueError("Check contact band")
        w = width
        s = self.scan
        y, x = np.where(np.isfinite(s.gaps))
        points = s.points(y, x) / self.H
        weight = s.gaps[y, x].astype(float)
        targets = []
        for h in heights:
            cost = weight + (9 * (points[:, 1] - h)) ** 2
            k = cost.argmin()
            targets.append(k)
        target = points[targets]
        dist = np.linalg.norm(points[:, None] - target[None], axis=-1).min(1)
        use = dist < w
        row, col = y[use], x[use]
        gain = np.exp(-1.5 * (dist[use] / w) ** 2)
        M = np.zeros((len(row), len(self.ids)))
        for (ix, b), tri in zip((s.first, s.second), self.ts):
            l = b[row, col].astype(float)
            M += np.einsum(
                "ni,nij->nj", np.c_[1.0 - l.sum(1), l], self.rows(tri[ix[row, col]])
            )
        D = np.maximum(0.0, weight[use] - margin)
        strength = bias * 4.0 * gain / np.linalg.norm(gain)
        A = np.vstack([self.reg, strength[:, None] * M])
        rhs = np.r_[np.zeros(len(self.reg)), strength * D]
        result = lsq_linear(
            A, rhs, bounds=(0.0, self.maximum), method="bvls", tol=1.0e-9
        )
        if not result.success:
            raise ValueError("Unable to solve contact band")
        d = np.zeros_like(self.p, dtype=float)
        d[self.ids] = soft * result.x[:, None] * self.normal
        return d
