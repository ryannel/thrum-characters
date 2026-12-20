"""Check parallax against the actual derivative of the proposed surface.

A single direction code can be pulled into place by moving its point in
range. That move can produce a false fold. Evaluate a coupled correction
before committing the shared surface. The two observed fields are immutable.
"""

import numpy as np
from base import unit, ramp
import cv2
from .tangent_fit import _ray_pixels
from .reconcile import EDGES, blur, expand, range_normals
from .lenses import sample_grid
from .overlap import slope_map
from .turn import inverse
from .membrane import solve
from raster import sample


def _proposal(p, seed, stride, *, passes=(0.007, 0.003)):
    """Find a nearby integrable surface using slopes in both images."""
    f, c = p.f, p.c
    domain = p.bgrid
    span = p.span
    pitch = c.scale
    scale = pitch * span
    y, x, uv, velocity = sample_grid(p, seed, stride=stride, mask=domain)
    if not len(x):
        return seed.copy()
    grid = np.zeros_like(seed[::stride, ::stride], "f")

    def dense(v):
        grid[y // stride, x // stride] = v
        return expand(grid, seed.shape[::-1], stride)

    rotation = np.float32(f.R @ c.R.T)
    baseline = np.linalg.norm(np.cross(f.R[2], c.R[2]))
    border = cv2.distanceTransform(np.uint8(domain), cv2.DIST_L2, 5)
    limit = ramp(0.0, 0.017 * scale, border)
    first = cv2.distanceTransform(np.uint8(p.grid), cv2.DIST_L2, 5)
    # Known incidence, paired visibility and a high confidence observation
    R = unit(p.oa.normal) @ rotation
    obj = unit(p.ob.normal)
    directions = obj[y, x]
    project = _ray_pixels(f, np.float32(uv), np.float32(velocity))
    a = unit(sample(R, uv[:, :2]))
    error0 = np.sum((a - directions) ** 2, axis=1)
    inverse0 = inverse(f, c, seed, domain, p.sa)
    gap = sample(inverse0, uv[:, :2]) - uv[:, 2]
    looking = directions @ rotation[2]
    visible = (
        ramp(-0.09, 0.12, looking)
        * ramp(-0.1, 0.24, a[:, 2])
        * ramp(0.0, 0.012 * f.scale * span, sample(first, uv[:, :2]))
        / (1.0 + (gap / (span * 0.012)) ** 2)
    )
    z = seed.copy()
    for radius in passes:
        other = unit(blur(R, max(0.4, radius * span * f.scale)))
        want = unit(blur(obj, max(0.4, radius * scale))[y, x])
        center = z[y, x] - seed[y, x]
        delta = radius * span / max(0.25, baseline)
        here = unit(sample(other, project(center)))
        deriv = (
            unit(sample(other, project(center + delta)))
            - unit(sample(other, project(center - delta)))
        ) * np.float32(0.5 / delta)
        mismatch = np.sum((here - want) ** 2, axis=1)
        cost = (
            visible * (1.0 + ramp(0.002, 0.08, mismatch - error0)) / (1.0 + (mismatch / 0.55) ** 2)
        )
        hess = np.einsum("ij,ij->i", deriv, deriv)
        residual = np.einsum("ij,ij->i", deriv, want - here)
        diag = 0.85 * dense(hess * cost) / pitch**2
        step = (
            0.85 * dense(np.clip(residual, -2 * delta * hess, 2 * delta * hess) * cost) / pitch**2
        )
        # encourage an integrable surface in both cameras
        n = unit(obj + 0.24 * np.stack([dense(visible * here[:, i]) for i in range(3)], axis=2))
        u, v, cos = slope_map(c, z, n, 0.13)
        diag0 = 1.0 / (0.061 * scale) ** 2
        w = diag + diag0
        target = z + (step + diag0 * (seed - z)) / w
        links = []
        gradients = []
        for (src, dst), slope in zip(EDGES, (u, v)):
            tg = 0.5 * (slope[src] + slope[dst])
            dz = seed[dst] - seed[src]
            confidence = ramp(0.0, 0.22, np.minimum(cos[src], cos[dst]))
            edge = (domain[src] & domain[dst]) / (1.0 + ((tg - dz) * pitch / 4.0) ** 4)
            gradients.append(dz + 0.974 * confidence * (tg - dz))
            links.append(edge * (0.18 + 0.82 * confidence))
        prop = solve(target, w, gradients, links, initial=z, iterations=25)
        z += 0.93 * limit * (prop - z)
    return z


def _conflict(p, z, stride):
    """Measure disagreement with the first image and with the local surface.

    A sample hidden from the first camera has no measured correspondence.
    Charge a penalty according to the incidence it would have there.
    """
    f, c = p.f, p.c
    y, x, uv, _ = sample_grid(p, z, stride=stride, mask=p.bgrid)
    geo = range_normals(c, z, y, x)
    src = p.ob.normal[y, x]
    m = unit(sample(p.oa.normal, uv[:, :2])) @ np.float32(f.R @ c.R.T)
    front = inverse(f, c, z, p.bgrid, p.sa)
    gap = sample(front, uv[:, :2]) - uv[:, 2]
    near = 1.0 / (1.0 + ((gap / (p.span * 0.0025)) ** 2))
    inc = src @ (p.c.R @ p.f.R[2])

    def error(a):
        err = np.maximum(0.0, 2.0 - 2.0 * np.einsum("ij,ij->i", src, a))
        return err * (1.0 + 0.55 * ramp(0.28, 0.65, err))

    N, G = error(m), error(geo)
    D = (z[y, x] - p.incoming["raw"][y, x]) / (0.12 * p.span)
    d = np.minimum(4.0, D * D)
    loss_n = near * N + (1.0 - near) * 0.28**2 * np.maximum(0.0, inc) ** 2
    loss_g = G + 0.04 * d
    loss = np.stack([loss_n, loss_g], axis=-1)
    out = np.zeros((*z[::stride, ::stride].shape, 2), "f")
    out[y // stride, x // stride] = np.where(np.isfinite(loss), loss, 0.0)
    return out


def agree(p, z, *, radius=0.024, eps=0.003, soft=0.015):
    """Propagate only local gains, penalising regressions in either signal."""
    if not p.bgrid.any() or not p.grid.any():
        return z.copy()
    stride = max(1, round(0.005 * p.c.scale * p.span))
    proposal = _proposal(p, z, stride)
    size = p.span * p.c.scale * radius / stride
    costs = [blur(_conflict(p, c, stride), size) for c in (z, proposal)]
    # Accumulate positive evidence only if improvement in both, or large
    # reduction of one error with only a small increase in the other.
    n, g = (costs[0] - costs[1]).transpose(2, 0, 1)
    benefit = n + g + np.minimum(n, 0.0) * 1.6 + np.minimum(g, 0.0) * 0.6
    wt = np.maximum(0.0, benefit - eps)
    alpha = blur(wt / (wt + soft), 0.58 * size)
    return z + expand(alpha, z.shape[::-1], stride) * (proposal - z)
