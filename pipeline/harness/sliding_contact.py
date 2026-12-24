"""Slide two surfaces past one another while preserving a lining and its support.

All coordinates are millimetres in one material frame. Start from known clear
poses. Nearest point planes on the cage and limit surface form a *local*
approximation. Test actual triangles throughout playback after installation.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from harness.surface_response import gradient
from harness.oral_pressure import near, weights
from harness.lid_motion import Planes


@dataclass(frozen=True)
class Bounds:
    rows: sparse.csr_matrix
    floor: np.ndarray

    def __post_init__(self):
        if (
            self.rows.shape[0] != len(self.floor)
            or self.floor.ndim != 1
            or not np.isfinite(self.rows.data).all()
            or not np.isfinite(self.floor).all()
            or self.floor.max(initial=0.0) > 1.0e-7
        ):
            raise ValueError("Invalid separation inequalities")

    def restrict(self, guess, buffer=1.0):
        """Keep violated or nearby active constraints when adding many poses."""
        if not np.isfinite(guess).all() or not np.isfinite(buffer) or buffer < 0:
            raise ValueError("Check proximity")
        d = self.rows @ np.asarray(guess).ravel() - self.floor
        use = d < buffer
        return Bounds(self.rows[use], self.floor[use])

    @classmethod
    def stack(cls, items):
        if not items:
            raise ValueError("Missing bounds")
        return cls(
            sparse.vstack([q.rows for q in items], format="csr"),
            np.concatenate([q.floor for q in items]),
        )

    def combination(self, controls):
        """The motion at a sample is a weighted sum of editable fields."""
        w = np.asarray(controls, float)
        if w.ndim != 1 or not np.isfinite(w).all() or not np.any(w):
            raise ValueError("Missing weights")
        return Bounds(
            sparse.hstack(
                [self.rows * k if k else sparse.csr_matrix(self.rows.shape) for k in w],
                format="csr",
            ),
            self.floor,
        )


def planes(op, vec, margin, amount=0.72, radius=11.0):
    if (
        op.shape[0] != len(vec)
        or vec.shape[1:] != (3,)
        or not np.isfinite(vec).all()
        or not 0.0 < amount < 1.0
        or not np.isfinite([margin, radius]).all()
        or margin <= 0.0
        or radius <= 0.0
    ):
        raise ValueError("Check surface correspondence")
    d = np.linalg.norm(vec, axis=1)
    live = (d < radius) & (d > 1.0e-6)
    u = vec[live] / d[live, None]
    R = Planes(op.shape[1]).matrix(op[live], u)
    return Bounds(R, np.minimum(margin, d[live] * amount) - d[live])


def lining(
    v, skin, inside, mobile, operators, obstacles, hard, *, margin=0.33, thickness=3.2
):
    """Vertex and centroid to obstacle, obstacle to skin, both sides of lining.

    Supplying both mappings matters. A tooth can clear the lip and still
    force the inner cheek out through the exterior surface.
    """
    if (
        skin.ndim != 2
        or skin.shape[1] != 3
        or inside.shape != (len(skin),)
        or inside.dtype != bool
        or mobile.shape != (len(v),)
        or mobile.dtype != bool
        or not np.any(mobile)
    ):
        raise ValueError("Check material masks")
    ids = np.flatnonzero(mobile)
    taps = np.unique(skin)
    idx = np.concatenate([np.repeat(taps[:, None], 3, 1), skin])
    sample = weights(idx, np.full(idx.shape, 1.0 / 3.0), len(v))
    points = obstacles[np.unique(hard)]
    results = []
    for op in operators:
        if op.shape != (len(v), len(v)):
            raise ValueError("Different point correspondence")
        body = op @ v
        mapping = op[:, ids]
        _, _, sep = near(obstacles, hard, sample @ body)
        results.append(planes(sample @ mapping, -sep, margin, 0.58))
        tri, bc, sep = near(body, skin, points)
        results.append(planes(weights(tri, bc, len(v)) @ mapping, sep, margin, 0.58))
        if not inside.any() or inside.all():
            continue
        for select in (inside, ~inside):
            target = skin[~select]
            left = np.setdiff1d(np.unique(skin[select]), np.unique(target))
            left = left[mobile[left]]
            if not len(left):
                continue
            tri, bc, sep = near(body, target, body[left])
            link = weights(tri, bc, len(v)) @ mapping - mapping[left]
            results.append(planes(link, sep, thickness, 0.75))
    return Bounds.stack(results)


def clip_derivative(v, limit):
    x = v.reshape(-1, 6)
    length = np.linalg.norm(x, axis=1)
    return (x * np.minimum(1.0, limit / np.maximum(length, 1.0e-9))[:, None]).reshape(
        -1, 3
    )


class Projection:
    """Joint global solve with local projections on strain and clearance.

    One column block per corrective, one set of linear inequalities per
    sampled transition. Preserve the undeformed points outside the support.
    """

    def __init__(
        self,
        shapes,
        tri,
        mobile,
        bounds,
        mass,
        *,
        limit=0.67,
        smooth=0.54,
        penalty=(12.0, 3.0),
        extra=None
    ):
        a, b = penalty
        points = np.asarray(shapes, dtype=float)
        m = np.asarray(mass, dtype=float)
        if (
            points.ndim != 3
            or points.shape[2:] != (3,)
            or not len(points)
            or not np.isfinite(points).all()
            or not 0.0 < limit < 1.0
            or not np.isfinite([a, b, smooth]).all()
            or min(a, b) <= 0.0
            or smooth < 0.0
            or mobile.shape != (points.shape[1],)
            or mobile.dtype != bool
            or not mobile.any()
            or m.shape != mobile.shape
            or not np.isfinite(m).all()
            or np.min(m[mobile]) <= 0.0
        ):
            raise ValueError("Check support, geometry or projection settings")
        self.base = points
        self.mobile = mobile
        self.limit = limit
        self.mass = np.tile(m[mobile], len(points))
        if bounds.rows.shape[1] != len(self.mass) * 3:
            raise ValueError("Check shared material coordinates")
        self.bounds = bounds
        self.penalty = a, b
        if (
            tri.ndim != 2
            or tri.shape[1:] != (3,)
            or not np.issubdtype(tri.dtype, np.integer)
            or np.any(tri < 0)
            or np.any(tri >= len(m))
        ):
            raise ValueError("Bad patch triangles")
        faces = tri[mobile[tri].any(1)]
        if not len(faces):
            raise ValueError("Empty region")
        D = sparse.block_diag(
            [gradient(v, faces)[:, mobile] for v in points], format="csr"
        )
        self.D = D
        A = bounds.rows
        lhs = (
            sparse.kron(
                sparse.diags(self.mass) + (smooth + a) * (D.T @ D),
                sparse.eye(3),
                format="csc",
            )
            + b * A.T @ A
        )
        self.guidance = 0.0
        if extra is not None:
            op, rhs = extra
            if (
                not sparse.issparse(op)
                or op.shape != (len(rhs), 3 * len(self.mass))
                or rhs.ndim != 1
                or not np.isfinite(op.data).all()
                or not np.isfinite(rhs).all()
            ):
                raise ValueError("Check observation constraints")
            lhs = lhs + op.T @ op
            self.guidance = op.T @ rhs
        self.factor = splu(lhs.tocsc())

    def solve(self, goal, *, iterations=360, initial=None):
        if (
            goal.shape != self.base.shape
            or not np.isfinite(goal).all()
            or iterations < 1
        ):
            raise ValueError("Check displacement fields")
        if initial is not None and (
            initial.shape != self.base.shape or not np.isfinite(initial).all()
        ):
            raise ValueError("Invalid warm start")
        delta = goal[:, self.mobile].reshape(-1, 3)
        anchor = (self.mass[:, None] * delta).ravel() + self.guidance
        u = (
            delta.copy()
            if initial is None
            else initial[:, self.mobile].reshape(-1, 3).copy()
        )
        a, b = self.penalty
        D = self.D
        A = self.bounds.rows
        lower = self.bounds.floor
        grad = clip_derivative(D @ u, self.limit)
        x = np.zeros_like(grad)
        z = np.maximum(A @ u.ravel(), lower)
        y = np.zeros_like(z)
        Dt = D.T
        At = A.T
        for i in range(iterations):
            rhs = anchor + a * (Dt @ (grad - x)).ravel() + b * (At @ (z - y))
            u = self.factor.solve(rhs).reshape(-1, 3)
            g = D @ u + x
            grad = clip_derivative(g, self.limit)
            x = g - grad
            q = A @ u.ravel() + y
            z = np.maximum(q, lower)
            y = q - z
        data = np.zeros(self.base.shape, float)
        data[:, self.mobile] = u.reshape(len(data), -1, 3)
        return data, dict(
            fields=len(data),
            elements=len(self.mass),
            planes=A.shape[0],
            iterations=iterations,
            max_gradient=float(np.linalg.norm((D @ u).reshape(-1, 6), axis=1).max()),
            margin_shortfall_mm=float(
                np.maximum(lower - A @ u.ravel(), 0.0).max(initial=0.0)
            ),
            peak_mm=float(np.linalg.norm(u, axis=1).max()),
        )


def separate(p, triangles, pairs, mobile, margin=0.22):
    """Add all nine relations for crossing triangles in a trial.

    Use a separating axis on a previously verified reference pose. A row
    with one fixed vertex includes only the other side of the inequality.
    """
    from harness.separation import axes

    if (
        not len(pairs)
        or pairs.ndim != 2
        or pairs.shape[1] != 2
        or not np.isfinite(margin)
        or margin <= 0.0
        or len(mobile) > len(p)
        or mobile.dtype != bool
        or mobile.ndim != 1
        or np.any(pairs < 0)
        or np.any(pairs >= len(triangles))
    ):
        raise ValueError("Check separating pairs")
    left, right = triangles[pairs].transpose(1, 0, 2)
    normals, gap = axes(p[left], p[right])
    if not np.all(gap > 1.0e-7):
        raise ValueError("Base triangles already touching")
    ii = np.repeat(left, 3, axis=1).ravel()
    jj = np.tile(right, (1, 3)).ravel()
    n = np.repeat(normals, 9, axis=0)
    offset = np.einsum("ij,ij->i", p[ii] - p[jj], n)
    stencils = sparse.eye(len(p), format="csr")[:, np.flatnonzero(mobile)]
    J = Planes(stencils.shape[1]).matrix(stencils[ii] - stencils[jj], n)
    if not J.nnz:
        raise ValueError("Both colliders fixed")
    return Bounds(J, np.repeat(np.minimum(margin, gap * 0.75), 9) - offset)


@dataclass(frozen=True)
class DrivenBounds:
    """Cuts relative to a known clear sample with prescribed bone motion.

    A positive floor is meaningful here. The old skin pose may be inside
    the newly posed rigid geometry. Ordinary Bounds still require a clear
    start. Passing this linear problem alone does not certify contact.
    """

    rows: sparse.csr_matrix
    floor: np.ndarray

    def __post_init__(self):
        if (
            not sparse.issparse(self.rows)
            or self.rows.shape[0] != len(self.floor)
            or self.floor.ndim != 1
            or not np.isfinite(self.floor).all()
            or not np.isfinite(self.rows.data).all()
            or not len(self.floor)
        ):
            raise ValueError("Check prescribed motion")
        empty = np.asarray(abs(self.rows).sum(1)).ravel() < 1.0e-12
        if np.any(empty & (self.floor > 1.0e-7)):
            raise ValueError("Both colliders fixed")

    @classmethod
    def from_motion(cls, clear, driven, tri, pairs, mobile, amount=1.0, margin=0.2):
        """One pose. Use old axes, subtract the exact new relative motion.
        Fixed objects can undergo arbitrary articulated transforms.
        """
        if (
            not np.isfinite(amount)
            or not 0 < amount <= 1
            or clear.shape != driven.shape
            or clear.ndim != 2
            or clear.shape[1] != 3
            or not np.isfinite(clear + driven).all()
            or len(mobile) > len(clear)
            or mobile.dtype != bool
            or mobile.ndim != 1
            or not mobile.any()
        ):
            raise ValueError("Check driving samples")
        all_points = np.ones(len(clear), bool)
        plane = separate(clear, tri, pairs, all_points, margin=margin)
        sel = np.flatnonzero(mobile)
        columns = (sel[:, None] * 3 + np.arange(3)).ravel()
        return cls(
            plane.rows[:, columns] * amount,
            plane.floor - plane.rows @ (driven - clear).ravel(),
        )

    @classmethod
    def stack(cls, items):
        if not items:
            raise ValueError("No motion planes")
        return cls(
            sparse.vstack([q.rows for q in items], format="csr"),
            np.concatenate([q.floor for q in items]),
        )
