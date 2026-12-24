"""Adapt the internal cheek and lip lining to rigid oral anatomy.

Units are millimetres. Use point-to-surface constraints during continuation
from a clear starting pose. Triangle contacts and the saved subdivision levels
must still be checked after fitting.
"""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from base import triangles, unit
from harness.surface import adjacency, oriented_area, dot
from harness.lid_motion import Planes
from harness.elastic import all_halves, limit_operator, jacobian
from harness.socket import triangle_nearest


def near(x, faces, query):
    """Barycentric samples in the current material configuration."""
    import bpy
    from mathutils.bvhtree import BVHTree

    ids, local = np.unique(faces, return_inverse=True)
    bvh = BVHTree.FromPolygons(
        x[ids].tolist(), local.reshape(-1, 3).tolist(), all_triangles=True
    )
    hits = np.fromiter(
        (bvh.find_nearest(t)[2] for t in query.tolist()), int, count=len(query)
    )
    tri = faces[hits]
    sep, bary = triangle_nearest(x[tri] - query[:, None])
    return tri, bary, sep


def weights(t, b, n):
    return sparse.csr_matrix(
        (b.ravel(), (np.arange(len(t)).repeat(3), t.ravel())), shape=(len(t), n)
    )


class Lining:
    def __init__(self, ref, q, inside):
        if q.shape[1] != 4 or inside.shape != (len(q),) or inside.dtype != bool:
            raise ValueError("Check lining on the quad cage")
        self.n = len(ref)
        self.faces = triangles(q[inside])
        self.inner = np.unique(self.faces)
        inner = np.isin(np.arange(self.n), self.inner)
        # One band outside the lining is part of the approaching wet lip.
        self.nearby = triangles(q[inner[q].any(1)])
        self.band = np.unique(self.nearby)
        self.external = triangles(q[~inner[q].any(1)])
        self.operators = [sparse.eye(self.n, format="csr"), limit_operator(q, self.n)]
        P = sparse.csr_matrix(
            (np.ones(len(self.inner)), (self.inner, np.arange(len(self.inner)))),
            shape=(self.n, len(self.inner)),
        )
        self.P = [(A @ P).tocsr() for A in self.operators]
        self.halves = all_halves(q[inner[q].any(1)])
        ring = np.unique(q[~inside & inner[q].any(1)])
        rim = np.isin(self.inner, ring)
        a, b, D = adjacency(q, self.n)
        length = np.linalg.norm(D @ ref, axis=1)
        w = np.clip(4.0 / np.maximum(length, 0.25), 0.25, 4.0)
        L = D.T @ sparse.diags(w) @ D
        reg = L + 0.06 * L.T @ L
        self.reg = (P.T @ reg @ P + sparse.diags(0.25 + 1.5 * rim)).tocsr()
        self.reg3 = sparse.kron(self.reg, sparse.eye(3), format="csr")

    def anatomy(self, A, planes, base, guess, query, margin, weight):
        v = base + A @ guess
        t, b, sep = near(v, self.nearby, query)
        # Exterior normals on the inside of the lips point into the air cavity.
        normal = unit(oriented_area(v, t))
        gap = dot(-sep, normal)
        valid = (gap < margin + 0.68) & (dot(sep, sep) < 4.5**2)
        if not valid.any():
            return
        B = weights(t[valid], b[valid], self.n)
        C = B @ A
        n = normal[valid]
        rhs = margin - dot(query[valid] - B @ base, n)
        planes.add(C, -n, rhs, weight)

    def thickness(self, planes, base, A, guess, minimum, weight):
        v = base + A @ guess
        points = v[self.inner]
        t, b, sep = near(v, self.external, points)
        B = weights(t, b, self.n)
        before = B @ base - base[self.inner]
        distance = np.linalg.norm(before, axis=1)
        n = unit(before)
        thickness = dot(sep, n)
        want = np.minimum(minimum, distance * 0.57)
        keep = (thickness < want + 1.6) & (distance > 1.0e-5)
        planes.add(
            (B @ A - A[self.inner])[keep], n[keep], (want - distance)[keep], weight
        )

    def orientation(self, planes, base, A, guess, weight):
        t = self.halves
        v = base + A @ guess
        J, _ = jacobian(base, t)
        rest = J @ base
        n = unit(np.cross(rest[::2], rest[1::2]))
        e = J @ v
        u, w = e[::2], e[1::2]
        ratio = dot(np.cross(u, w), n)
        active = ratio < 0.87
        H = J @ A
        Hu = H[::2][active]
        Hw = H[1::2][active]
        nn = n[active]
        Q = planes.matrix(Hu, np.cross(w[active], nn)) + planes.matrix(
            Hw, np.cross(nn, u[active])
        )
        if len(nn):
            planes.record(Q, 0.38 - ratio[active] + Q @ guess.ravel(), weight)


def project(planes, reg, guess, steps=110):
    diagonal = planes.seal().ravel()
    H = reg
    a = 1 / np.sqrt(H.diagonal() + diagonal * 0.12)

    def energy(x):
        y = x * a
        g = H @ y
        value, h = planes.evaluate(y)
        return 0.5 * (y @ g) + value, (g + h.ravel()) * a

    solution = minimize(
        energy,
        guess.ravel() / a,
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=steps, ftol=1.0e-11, gtol=1.0e-7, maxcor=14),
    )
    if not np.isfinite(solution.fun):
        raise ValueError("Unstable contact")
    return (solution.x * a).reshape(-1, 3)


def settle(
    lining, poses, *, steps=6, margin=0.43, minimum=1.5, stiffness=42.0, trace=False
):
    """One support deformation shared by every pose in the collection."""
    if steps < 2 or not poses:
        raise ValueError("Need poses and continuation")
    x = np.zeros((len(lining.inner), 3))
    for k in range(steps + 2):
        f = min(1.0, (k + 1) / steps)
        planes = Planes(len(x))
        for base, origin, dest in poses:
            query = origin + f * (dest - origin)
            for op, A in zip(lining.operators, lining.P):
                rest = op @ base
                lining.anatomy(A, planes, rest, x, query, margin * f, stiffness)
                lining.thickness(planes, rest, A, x, minimum, stiffness * 3.0)
            lining.orientation(planes, base, lining.P[0], x, stiffness * 3.0)
        if not planes.blocks:
            continue
        y = project(planes, lining.reg3, x)
        if trace:
            print(
                k,
                sum(map(len, planes.goal)),
                round(np.max(np.linalg.norm(y, axis=1)), 2),
                round(abs(y - x).max(), 2),
                flush=True,
            )
        x = y
    return lining.P[0] @ x
