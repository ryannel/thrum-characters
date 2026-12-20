"""Fit stereo range and surface direction on fixed native image grids.

Each observation is attached to one sensor ray. The scalar unknown at each
incoming pixel is its axial depth. In overlap, the corresponding measurement
in the first view moves along its epipolar line. Elsewhere only the tangent
and the incoming range prior are used. No appearance values are adjusted.
"""

import cv2
import numpy as np

from base import ramp, unit
from raster import sample
from .lenses import sample_grid
from .membrane import solve
from .overlap import slope_map
from .reconcile import EDGES, blur, expand
from .turn import inverse


def _ray_pixels(front, uv, velocity):
    """Project arbitrary range increments through a finite or parallel lens.

    sample_grid reports the motion at exactly +1 range unit. Perspective
    division changes that velocity along a ray. Z remains affine.
    """
    k = getattr(front, "inverse_distance", 0.0)
    denom = 1.0 - k * (uv[:, 2] - front.offset[2])
    rate = (k * velocity[:, 2] / denom).astype("f")
    motion = velocity[:, :2] * (1.0 - rate[:, None])

    def project(delta):
        return uv[:, :2] + motion * (delta / (1.0 - rate * delta))[:, None]

    return project


def _directions(p, seed):
    """Weight measured slopes by incidence and stay on one side of range steps."""
    pitch = p.c.scale
    dx, dy, incidence = slope_map(p.c, seed, p.ob.normal, 0.17)
    links, wanted = [], []
    for field, (a, b) in zip((dx, dy), EDGES, strict=True):
        tangent = 0.5 * (field[a] + field[b])
        original = seed[b] - seed[a]
        cos = np.minimum(incidence[a], incidence[b])
        confidence = ramp(0.03, 0.24, cos)
        agreement = 1.0 / (1.0 + (pitch * (original - tangent) / 5.0) ** 4)
        together = p.bgrid[a] & p.bgrid[b]
        links.append(together * (0.08 + 0.92 * np.clip(cos, 0.0, 1.0) ** 2) * agreement)
        wanted.append(original + 0.94 * confidence * (tangent - original))
    return links, wanted


def refine(p, seed, *, range_trust=0.3, scales=(0.026, 0.018, 0.012, 0.008, 0.005, 0.003)):
    """Minimise cross-view direction error with a physical slope penalty.

    Scale controls the support for comparing directions, the travel allowed
    by a linearisation and its damping. Only this data term is subsampled.
    The gradient solve always runs at the true incoming resolution.
    """
    f, c = p.f, p.c
    domain = p.bgrid
    if not domain.any() or not p.grid.any():
        return seed.copy()
    pitch = c.scale
    span = p.span
    stride = max(1, round(0.006 * pitch * span))
    y, x, uv, velocity = sample_grid(p, seed, stride=stride, mask=domain)
    if not len(x):
        return seed.copy()
    grid = np.zeros_like(domain[::stride, ::stride], dtype="f")

    def dense(v):
        grid[y // stride, x // stride] = v
        return expand(grid, seed.shape[::-1], stride)

    rotation = np.float32(f.R @ c.R.T)
    baseline = np.linalg.norm(np.cross(f.R[2], c.R[2]))
    if baseline < 1.0e-5:
        raise ValueError("Parallax required to compare range")
    on_first = cv2.distanceTransform(np.uint8(p.grid), cv2.DIST_L2, 5)
    border = cv2.distanceTransform(np.uint8(domain), cv2.DIST_L2, 5)
    limit = ramp(0.0, 0.02 * pitch * span, border)
    depth = inverse(f, c, seed, domain, p.sa)
    diff = sample(depth, uv[:, :2]) - uv[:, 2]
    near = 1.0 / (1.0 + (diff / (span * 0.02)) ** 2)
    inside = ramp(0.0, 0.02 * span * f.scale, sample(on_first, uv[:, :2]))
    looking = p.ob.normal[y, x] @ rotation[2]
    visible = np.float32(near * inside * ramp(-0.08, 0.18, looking))
    project = _ray_pixels(f, np.float32(uv), np.float32(velocity))
    directions = unit(p.oa.normal) @ rotation
    links, wanted = _directions(p, seed)
    z = seed.copy()
    prior = (0.47 / (span * 0.16)) ** 2
    measured = p.incoming["z"]
    valid = domain & p.incoming["mask"] & np.isfinite(measured)
    measured = np.where(valid, measured, seed)
    drift = np.where(valid, measured - seed, 0.0)
    # The calibrated range is a weak absolute anchor. Compress the force of
    # large discrepancies without suppressing their measured error.
    strength = prior * range_trust * valid / np.sqrt(1.0 + (drift / (span * 0.16)) ** 2)
    for scale in scales:
        other = unit(blur(directions, max(0.5, scale * span * f.scale)))
        target = unit(blur(p.ob.normal, max(0.5, scale * span * pitch))[y, x])
        displacement = z[y, x] - seed[y, x]
        delta = scale * span / max(0.25, baseline)
        center = unit(sample(other, project(displacement)))
        plus = unit(sample(other, project(displacement + delta)))
        minus = unit(sample(other, project(displacement - delta)))
        derivative = (plus - minus) / np.float32(2.0 * delta)
        curvature = np.einsum("ij,ij->i", derivative, derivative)
        residual = np.einsum("ij,ij->i", target - center, derivative)
        wt = visible * limit[y, x] * ramp(-0.16, 0.22, center[:, 2])
        step = 1.3 * delta * curvature
        rhs = dense(wt * np.clip(residual, -step, step))
        weight = dense(wt * curvature) + prior + strength + (0.025 / delta) ** 2
        goal = z + (rhs + prior * (seed - z) + strength * (measured - z)) / weight
        conductance = []
        for (a, b), link, g in zip(EDGES, links, wanted, strict=True):
            angular = (pitch * (z[b] - z[a] - g)) ** 2
            conductance.append(link / np.sqrt(1.0 + angular / (1.0 + angular * 0.1)))
        prop = solve(
            goal,
            weight * domain / (0.115 * pitch**2),
            wanted,
            conductance,
            iterations=22,
            initial=z,
        )
        z += 0.84 * limit * (prop - z)
    return z
