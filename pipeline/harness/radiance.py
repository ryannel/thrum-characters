"""An explicitly limited photometric detail hypothesis for a connected surface.

Use log image intensity so scale enters as a constant offset. The independent
views need neither a shared light nor a shared albedo. Low spatial frequencies
are discarded. Only scalar displacements along the current normals are fitted.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from base import ramp, normals
from harness.surface import adjacency, surface_spacing, dot, linear


def basis(n):
    x, y, z = np.moveaxis(n, -1, 0)
    return np.stack(
        [x, y, z, x * y, x * z, y * z, x * x - y * y, z * z, np.ones_like(z)], axis=-1
    )


def derivative(n, c):
    x, y, z = np.moveaxis(n, -1, 0)
    return np.stack(
        [
            c[0] + y * c[3] + z * c[4] + 2 * x * c[6],
            c[1] + x * c[3] + z * c[5] - 2 * y * c[6],
            c[2] + x * c[4] + y * c[5] + 2 * z * c[7],
        ],
        axis=-1,
    )


def fit_light(n, intensity, weight):
    use = np.flatnonzero((weight > 0.02) & np.isfinite(intensity))
    if len(use) < 500:
        raise ValueError("Insufficient reliable samples to infer light")
    ids = use[:: max(1, len(use) // 45000)]
    X = basis(n.reshape(-1, 3)[ids]).astype(float)
    obs = intensity.ravel()[ids]
    w = weight.ravel()[ids]
    reg = np.diag([0.01] * 3 + [0.05] * 5 + [0.0]) * w.sum() * 0.035
    c = np.zeros(9)
    c[8] = np.median(obs)
    for _ in range(6):
        B = X.T * (w / (1.0 + ((obs - X @ c) / 0.092) ** 2))
        c = np.linalg.solve(B @ X + reg, B @ obs)
    return c, float(np.median(abs(obs - X @ c)))


def tangent_gradient(v, n, a, b):
    """Least squares directional derivative on the one-ring, invariant to valence.

    For scalar height d, the first variation of the unit normal is -grad d.
    The basis and least squares are computed in physical surface coordinates.
    """
    i = np.r_[a, b]
    j = np.r_[b, a]
    e = v[j] - v[i]
    e -= n[i] * dot(e, n[i])[:, None]
    w = 1.0 / np.maximum(1e-14, dot(e, e))
    M = np.zeros((len(v), 3, 3))
    np.add.at(M, i, w[:, None, None] * e[:, :, None] * e[:, None, :])
    M += n[:, :, None] * n[:, None, :]
    inv = np.linalg.inv(M + np.eye(3)[None] * 1e-7)
    t = np.einsum("nij,nj->ni", inv[i], e * w[:, None])
    return i, j, t


@dataclass
class Shade:
    derivative: np.ndarray
    residual: np.ndarray
    confidence: np.ndarray


class LightRelief:
    def __init__(self, v, q):
        self.v = v
        self.n = normals(v, q)
        a, b, self.D = adjacency(q, len(v))
        self.mass = surface_spacing(self.D, v)
        self.i, self.j, self.t = tangent_gradient(v, self.n, a, b)
        self.L = (self.D.T @ self.D).tocsr()
        self.slope = sparse.csr_matrix((len(v), len(v)))
        self.rhs = np.zeros(len(v))

    def operator(self, direction, cavity):
        # The small cavity term is an inferred diffuse occlusion response.
        # Units are log brightness / m for both terms.
        gain = -dot(self.t, direction[self.i])
        row = np.bincount(self.i, weights=gain, minlength=len(self.n))
        A = sparse.csr_matrix((gain, (self.i, self.j)), shape=self.L.shape)
        return A + sparse.diags(cavity - row)

    def add(self, signal, cavity):
        if not (
            np.isfinite(signal.residual).all()
            and np.isfinite(signal.confidence).all()
            and np.isfinite(signal.derivative).all()
        ):
            raise ValueError("Non-finite measurement")
        A = self.operator(signal.derivative, cavity)
        weighted = A.T @ sparse.diags(signal.confidence * self.mass)
        self.slope += weighted @ A
        self.rhs += weighted @ signal.residual

    def solve(
        self, free, radius=0.016, tension=0.042, bend=0.008, amplitude=1.0, cap=0.0018
    ):
        if radius <= 0 or cap <= 0 or tension < 0 or bend < 0 or (free < 0).any():
            raise ValueError("Invalid spatial prior")
        active = free > 0.001
        if not active.any():
            return np.zeros_like(self.v)
        anchor = (0.000025 + self.mass / radius**2 * 0.09) / np.maximum(free, 1e-4) ** 2
        M = (
            self.slope
            + tension * self.L
            + bend * (self.L @ self.L)
            + sparse.diags(anchor)
        )
        d = np.zeros(len(free))
        d[active] = linear(M.tocsr()[active][:, active], self.rhs[active])
        d = cap * np.tanh(amplitude * d / cap) * ramp(0, 0.35, free)
        return self.n * d[:, None]

    def consensus(self, observations, cavity, weight):
        """Suppress photometric details without independent support at the same site.

        Each view supplies a scalar constraint on two slopes and cavity height.
        Compare pairs using how similar their lighting Jacobians are in the
        tangent plane. A dark patch under opposing lights is weak evidence.
        """
        if not 0 <= weight <= 1:
            raise ValueError("Check trust")
        if weight == 0:
            return observations
        unit_height = cavity * 0.008

        def slope(o):
            direction = o.derivative
            t = direction - self.n * dot(self.n, direction)[:, None]
            return t, np.sqrt(dot(t, t) + unit_height**2 + 1.0e-10)

        cues = [slope(o) for o in observations]
        step = (
            0.46
            * np.clip(0.0025**2 / self.mass, 0.0, 1)
            / np.maximum(self.L.diagonal(), 1)
        )
        out = []
        for i, o in enumerate(observations):
            a, x = cues[i]
            share = np.zeros(len(self.v))
            total = np.zeros_like(share)
            for j, other in enumerate(observations):
                if i == j:
                    continue
                b, y = cues[j]
                alignment = (dot(a, b) + unit_height**2) / (x * y)
                agree = (
                    2
                    * o.residual
                    * other.residual
                    / (o.residual**2 + other.residual**2 + 0.009**2)
                )
                mutual = np.minimum(o.confidence, other.confidence) ** 0.64
                share += mutual * alignment * agree
                total += mutual
            data = np.column_stack([share, total])
            for _ in range(7):
                data -= step[:, None] * (self.L @ data)
            correlation = data[:, 0] / np.maximum(0.05, data[:, 1])
            trust = ramp(0.015, 0.22, data[:, 1]) * ramp(0.01, 0.46, correlation)
            out.append(
                Shade(
                    o.derivative,
                    o.residual,
                    o.confidence * ((1.0 - weight) + weight * trust),
                )
            )
        return out
