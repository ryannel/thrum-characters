"""Passive lip response to the anterior teeth.

A small spatial field on the actual pose moves both sides of a wet seam
together. Fit it to unilateral depth constraints, then check every triangle.
All coordinates and lengths are millimetres.
"""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from harness.oral_pressure import weights
from harness.elastic import all_halves, limit_operator
from raster import raster


def quadrature(p, faces, step=0.56):
    """Include samples on steep, thin triangles where a z-buffer has no pixels."""
    if step <= 0 or not np.isfinite(step):
        raise ValueError("Check sample spacing")
    lengths = np.linalg.norm(p[faces] - p[np.roll(faces, 1, 1)], axis=2).max(1)
    count = np.clip(np.ceil(lengths / step), 2, 42).astype(int)
    out = []
    for n in np.unique(count):
        ids = faces[count == n]
        a, b = np.tril_indices(n + 1)
        w = np.c_[n - a, a - b, b] / n
        t = np.repeat(ids, len(a), 0)
        out.append(weights(t, np.tile(w, (len(ids), 1)), len(p)))
    return sparse.vstack(out, format="csr")


def columns(anchor, query, tri, p, pitch=0.125):
    """Clip the constraints to the anterior face of the hard surfaces."""
    scale = 1.0 / pitch
    size = np.array([round(62 * scale), round(62 * scale)])
    eye = (p - anchor) * [scale, -scale, 1.0] + np.r_[size // 2, 0.0]
    _, _, z = raster(eye, tri, *size)
    uv = (query - anchor) * [scale, -scale, 1.0] + np.r_[size // 2, 0.0]
    i, j = np.rint(uv[:, :2]).astype(int).T
    inside = (i >= 0) & (j >= 0) & (i < size[0]) & (j < size[1])
    rhs = z[j.clip(0, size[1] - 1), i.clip(0, size[0] - 1)] - uv[:, 2]
    return np.where(inside, rhs, -1.0e3)


def kernel(x, centers, reach):
    d = cKDTree(x).sparse_distance_matrix(
        cKDTree(centers), 3.3 * reach, output_type="coo_matrix"
    )
    d.data = np.exp(-0.5 * (d.data / reach) ** 2)
    return d.tocsr()


class Support:
    def __init__(self, q, anchor, wall, level=True):
        self.anchor = anchor
        n = q.max() + 1
        self.n = n
        self.transforms = [sparse.eye(n, format="csr")]
        if level:
            self.transforms.append(limit_operator(q, n))
        q0 = q[wall[q].any(1)]
        self.index = np.unique(q0)
        self.faces = all_halves(q0)

    def depth(self, pose, tri, target, margin=0.43, extent=8.0, spacing=0.65):
        blocks = []
        for op in self.transforms:
            p = op @ pose
            a = p[self.faces] - self.anchor
            near = (
                (abs(a[:, :, 0]).min(1) < 26.0)
                & (a[:, :, 2].max(1) > -23.0)
                & (abs(a[:, :, 1]).min(1) < 23.0)
            )
            sample = quadrature(p, self.faces[near], step=spacing)
            xyz = sample @ p
            rhs = columns(self.anchor, xyz, tri, target)
            select = (
                (rhs > -margin) & (rhs < extent) & (xyz[:, 2] > self.anchor[2] - 24.0)
            )
            if not np.any(select):
                continue
            # One strongest condition per submillimetre cell.
            select = np.flatnonzero(select)
            coords = np.rint((xyz[select] - self.anchor) / 0.58).astype(int)
            order = np.argsort(-rhs[select])
            _, first = np.unique(coords[order], axis=0, return_index=True)
            take = select[order[first]]
            blocks.append((sample[take] @ op, rhs[take] + margin))
        if not blocks:
            return None
        return sparse.vstack([b[0] for b in blocks], format="csr"), np.concatenate(
            [b[1] for b in blocks]
        )

    def correct(
        self, pose, tri, target, margin=0.43, extent=8.0, radius=5.0, spacing=0.65
    ):
        field = self.depth(pose, tri, target, margin, extent, spacing)
        if field is None:
            return np.zeros_like(pose), dict(samples=0)
        A, rhs = field
        origin = A @ pose
        grid = np.rint((origin - self.anchor) / (0.8 * radius)).astype(int)
        order = np.argsort(-rhs)
        _, ids = np.unique(grid[order], axis=0, return_index=True)
        centers = origin[order[ids]]
        K = kernel(pose, centers, radius)
        G = (A @ K).toarray()
        # Positive superposition. Ground the response to the smallest requested
        # excursion, with a penalty on compression and unsupported creasing.
        norm = K.T @ K
        B = norm.toarray() * 0.0004 + np.eye(len(centers))
        weight = 37.0

        def fun(x):
            short = np.minimum(G @ x - rhs, 0.0)
            y = B @ x
            return 0.5 * (x @ y + weight * (short @ short)), y + weight * (short @ G)

        result = minimize(
            fun,
            np.zeros(len(centers)),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] * len(centers),
            options=dict(ftol=1.0e-10, maxiter=125),
        )
        delta = np.zeros_like(pose)
        delta[:, 2] = K @ result.x
        return delta, dict(
            samples=len(rhs),
            centers=len(centers),
            need=float(rhs.max()),
            actual=float(delta[:, 2].max()),
            short=float((rhs - G @ result.x).max()),
        )
