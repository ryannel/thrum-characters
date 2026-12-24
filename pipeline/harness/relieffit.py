"""Recover band-limited relief from one or more registered local normal observations."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from base import unit, ramp, normals, triangles
from raster import sample
from harness.surface import visible, adjacency, surface_spacing, dot


@dataclass
class Observation:
    framing: object
    field: np.ndarray
    weight: float = 1.0
    warp: object = None
    confidence: object = None

    def project(self, v, n, q, mid):
        sensor, shift = self.framing.fitted()
        R, p, z, weight = visible(sensor.view, sensor.cam, v + shift, n, triangles(q))
        a, b = mid
        x = (p[a] + p[b]) * 0.5
        if self.warp is not None:
            x = self.warp(x)
        normal = unit(sample(self.field, x) @ R)
        confidence = np.sqrt(weight[a] * weight[b])
        if self.confidence is not None:
            confidence *= sample(self.confidence, x)
        reference = unit(n[a] + n[b])
        confidence *= ramp(0.18, 0.83, dot(normal, reference)) * self.weight
        return normal, confidence


def gradients(v, q, obs, axis=None):
    """For every observed edge, solve T · (p_j + d_j a_j - p_i - d_i a_i) = 0."""
    n = normals(v, q)
    a, b, D = adjacency(q, len(v))
    edge = D @ v
    mass = surface_spacing(D, v)
    if axis is None:
        axis = n
    gain = []
    for data in obs:
        target, conf = data.project(v, n, q, (a, b))
        # Aspect correction approximates integral over surface area in metres.
        aspect = 0.5 * (mass[a] + mass[b]) / np.maximum(dot(edge, edge), 1.0e-12)
        scale = np.clip(aspect, 0.27, 4.0)
        gain.append((target, conf * scale))
    return GradientField(v, q, D, a, b, mass, edge, axis, gain)


@dataclass
class GradientField:
    v: np.ndarray
    q: np.ndarray
    D: object
    a: np.ndarray
    b: np.ndarray
    mass: np.ndarray
    edge: np.ndarray
    axis: np.ndarray
    gains: list

    def solve(
        self, free, radius=0.006, membrane=0.06, bend=0.021, amplitude=1.0, limit=0.002
    ):
        a, b, D = self.a, self.b, self.D
        if radius <= 0 or limit <= 0 or np.min(free) < 0 or not np.isfinite(free).all():
            raise ValueError("Check distance and mobility")
        active = free > 0.001
        if not active.any():
            return np.zeros_like(self.v)
        disp = sparse.diags(1.0 / np.maximum(1.0e-6, free) ** 2)
        L = D.T @ D
        reg = (
            membrane * L
            + bend * (L @ L)
            + disp @ sparse.diags(self.mass / radius**2 + 0.0002)
        )
        mat = reg.tocsr()[active][:, active]
        rhs = np.zeros(active.sum())
        for target, weight in self.gains:
            coef_a = dot(self.axis[a], target)
            coef_b = dot(self.axis[b], target)
            A = sparse.csr_matrix(
                (
                    np.c_[-coef_a, coef_b].ravel(),
                    (np.arange(len(a)).repeat(2), np.c_[a, b].ravel()),
                ),
                shape=D.shape,
            )
            A = A[:, active]
            W = A.T @ sparse.diags(weight)
            mat += W @ A
            rhs -= W @ dot(target, self.edge)
        out = np.zeros(len(active))
        out[active] = spsolve(mat.tocsc(), rhs)
        out = limit * np.tanh(amplitude * out / limit)
        return self.axis * (out * ramp(0.0, 0.5, free))[:, None]
