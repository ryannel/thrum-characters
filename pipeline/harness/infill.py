"""Fill uncertain areas on a connected mesh using a registered solid.

Lengths in metres, vertex coordinates in the same frame. The optional broad warp
maps *queries* to the solid. It is never applied to the skin or to the skeleton.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from base import unit, ramp, triangles, normals
from harness.surface import (
    adjacency,
    carrier,
    dot,
    surface_spacing,
    linear,
    damp_foldovers,
    fuse,
)


@dataclass
class Gate:
    n: np.ndarray
    area: np.ndarray
    missing: np.ndarray
    protected: np.ndarray
    movable: np.ndarray
    diff: sparse.csr_matrix
    stiffness: sparse.csr_matrix


def clearance(v, n, mobile, adjacency, width=0.019):
    """Lock close, oppositely facing skin and feather the lock over neighbours.

    This is a conservative filter. It cannot certify collision-free geometry.
    """
    if width <= 0:
        raise ValueError("Invalid clearance")
    free = np.asarray(mobile) > 0
    gate = np.ones(len(v))
    if not free.any() or len(v) < 2:
        return gate
    dist, near = cKDTree(v).query(v[free], k=max(2, min(len(v), 64)))
    opposed = dot(n[free, None], n[near]) < -0.10
    nearest = np.where(opposed, dist, np.inf).min(1)
    gate[free] = ramp(0.7 * width, 1.35 * width, nearest)
    d = abs(adjacency)
    # Star-shaped stencils include the centre, so a first-ring minimum keeps
    # a closed band even at the crest of a crease.
    a, b = d.indices.reshape(-1, 2).T
    edge = np.minimum(gate[a], gate[b])
    np.minimum.at(gate, a, edge)
    np.minimum.at(gate, b, edge)
    return gate


def measure(v, q, freedom, sensors, guard=True):
    """Measure which displacements can still be constrained by the inputs."""
    a, b, d = adjacency(q, len(v))
    area = surface_spacing(d, v)
    n = carrier(v, q, area, d, 0.010)
    f = triangles(q)
    original = normals(v, q)
    if not sensors:
        raise ValueError("An observation is needed to distinguish gaps from support")
    signals = [s.scatter(v, original, f) for s in sensors]
    _, visible, _, depth = fuse(signals, original)
    missing = ramp(0.82, 0.08, np.maximum(visible, depth))
    # Every active silhouette constraint pins the barycentric displacement to
    # zero. Endpoints of a contour segment should not slide in opposite directions.
    influence = np.zeros(len(v))
    for sensor in sensors:
        B, _, _ = sensor.contours(v, n, f)
        influence += np.asarray(abs(B).sum(0)).ravel()
    protected = ramp(0.01, 0.65, influence)
    mobility = ramp(0.32, 0.95, np.asarray(freedom))
    if guard:
        mobility *= clearance(v, original, mobility, d)
    h = np.sqrt(area)
    w = (
        np.clip(
            (0.5 * (h[a] + h[b])) / np.maximum(1.0e-5, np.linalg.norm(d @ v, axis=1)),
            0.35,
            3.2,
        )
        ** 1.25
    )
    return Gate(n, area, missing, protected, mobility, d, d.T @ sparse.diags(w) @ d)


def queries(v, q, solid, sn, gate, radii=(0.084, 0.073, 0.062, 0.055, 0.050, 0.046)):
    """Pose alignment by low-frequency point-to-plane displacements on the rig.

    A pair inconsistent with the skin normal or distant relative to the body
    is unlikely to be the same surface. Limit their contribution. For tangential
    motion favour the smoothest extension of nearby measurements.
    """
    if len(solid) < 8 or sn.shape != solid.shape or not np.isfinite(sn).all():
        raise ValueError("Need at least eight oriented samples")
    if any(r <= 0 or not np.isfinite(r) for r in radii):
        raise ValueError("Invalid alignment radius")
    t = cKDTree(solid)
    n0 = normals(v, q)
    delta = np.zeros_like(v)
    for radius in radii:
        trial = v + delta
        dist, idx = t.query(trial, k=8)
        warm = unit(sn[idx].mean(axis=1))
        ray = unit(0.5 * n0 + warm)
        p = solid[idx].mean(axis=1)
        gap = dot(p - trial, ray)
        w = (
            ramp(0.05, 0.70, dot(n0, warm))
            * ramp(0.068, 0.016, dist[:, 0])
            / (1 + (gap / 0.028) ** 2)
        )
        anchor = gate.area / radius**2
        # The previous solution supplies the unmeasured tangent component.
        target = delta + (w * np.clip(gap, -0.035, 0.035))[:, None] * ray
        delta = linear(
            gate.stiffness + sparse.diags(1.025 * anchor),
            anchor[:, None] * target,
        )
    return delta


def extend(
    v, q, gate, distance, certainty, gain=1.0, lock=1.0, radius=0.016, maximum=0.013
):
    """Constrained residual between the current estimate and a compatible solid.

    Data confidence fades inside visible regions. A separate displacement penalty
    and Dirichlet pins protect geometry where there is already strong evidence.
    """
    if (
        not np.isfinite([radius, maximum, gain, lock]).all()
        or radius <= 0
        or maximum <= 0
        or gain < 0
        or lock <= 0
    ):
        raise ValueError("Invalid width, bound, gain or pin")
    if (
        len(v) != len(gate.area)
        or distance.shape != gate.area.shape
        or certainty.shape != gate.area.shape
    ):
        raise ValueError("Mismatched observations")
    if not np.all(np.isfinite(distance)) or not np.all(np.isfinite(certainty)):
        raise ValueError("Invalid measurements")
    unseen = gate.missing * (1 - gate.protected) * gate.movable
    weight = gate.area / radius**2
    pin = (1 - unseen) ** 2 * (1.3 + 5.0 * weight) * lock
    evidence = np.clip(certainty, 0, 1) * weight * unseen
    L = gate.stiffness
    bend = np.clip((0.006**2 / gate.area), 0.018, 0.60)
    M = (
        L + L @ sparse.diags(bend) @ L + sparse.diags(pin + evidence + 0.08 * weight)
    ).tocsr()
    can = (gate.movable > 0) & (unseen > 0.001)
    d = np.zeros(len(v))
    if can.any():
        b = evidence * np.clip(distance, -maximum, maximum)
        d[can] = linear(M[can, :][:, can], b[can])
    d = np.clip(gain * d, -maximum, maximum)
    trial = v + gate.n * d[:, None]
    final, scale = damp_foldovers(v, trial, triangles(q), gate.diff)
    return final, d * scale
