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


def bounded_relief(v, q, motion, budget=0.28, rounds=30, check=None):
    """Retreat locally at large displacement gradients or self intersections.

    Use material distances, not projected edge lengths. On either triangle
    split, ||d(delta)/dx||_2 <= b bounds every in-plane stretch by 1 +/- b
    through the entire additive edit. Contacts are tested at the endpoint.
    No photograph, region label, or subject-specific parameter is needed.
    """
    from harness.elastic import all_halves, jacobian, stretches
    from harness.contact import crossings

    if not 0 < budget < 1 or motion.shape != v.shape or not np.isfinite(motion).all():
        raise ValueError("Check displacement and strain budget")
    test = crossings if check is None else check
    t = all_halves(q)
    f = triangles(q)
    J, _ = jacobian(v, t)
    D = abs(adjacency(q, len(v))[2])
    A = D.T @ D
    scale = np.maximum(1, np.asarray(A.sum(1)).ravel())
    gain = np.ones(len(v))
    trace = []
    for _ in range(rounds):
        d = motion * gain[:, None]
        high = stretches(J @ d)[1]
        bad = high > budget
        pairs = test(v + d, f) if not bad.any() else None
        trace.append(
            dict(
                slope=float(high.max()),
                high=int(bad.sum()),
                pairs=None if pairs is None else len(pairs),
            )
        )
        if not bad.any() and not len(pairs):
            return d, dict(
                changed=int((gain < 0.999).sum()),
                minimum=float(gain.min()),
                history=trace,
            )
        drag = np.ones(len(v))
        if bad.any():
            np.minimum.at(
                drag,
                t[bad].ravel(),
                np.clip(0.84 * budget / high[bad], 0.15, 0.66).repeat(3),
            )
        else:
            drag[f[pairs].ravel()] = 0.5
        # A regular taper prevents introducing a sharp step one ring away.
        for _ in range(7):
            drag = np.minimum(drag, (A @ drag) / scale)
        gain *= drag
    raise ValueError(f"Unable to bound displacement within {rounds} iterations")


def curvature_gain(v, q, d, radius_fraction):
    """Keep offsets small relative to the curvature radius of a skin fold.

    A normal offset of radius 1/k collapses an osculating circle. Estimate
    the maximum normal derivative on both triangulations, then diffuse a
    local upper bound into neighbouring material. A flat patch is unchanged.
    """
    from harness.elastic import all_halves, jacobian, stretches

    if not 0 < radius_fraction < 1:
        raise ValueError("Check offset to curvature radius ratio")
    t = all_halves(q)
    J, _ = jacobian(v, t)
    curvature = stretches(J @ normals(v, q))[1]
    k = np.zeros(len(v))
    np.maximum.at(k, t.ravel(), curvature.repeat(3))
    risk = k * np.linalg.norm(d, axis=1)
    gain = np.minimum(1, radius_fraction / np.maximum(risk, 1e-10))
    D = abs(adjacency(q, len(v))[2])
    A = D.T @ D
    scale = np.maximum(1, np.asarray(A.sum(1)).ravel())
    for _ in range(8):
        gain = np.minimum(gain, (A @ gain) / scale)
    return gain
