"""Resolve disagreement where two range maps see the same surface.

Use the original two sensor grids throughout. Search only along actual rays.
A correspondence that improves the stored normals can bend the geometry.
Compare the original and the proposed range fields before transferring
anything to the first camera. The check on the exported mesh is independent.
"""

import cv2
import numpy as np

from base import ramp, unit
from raster import sample
from .contacts import grids
from .lenses import sample_grid
from .membrane import solve
from .overlap import slope_map
from .turn import inverse


EDGES = ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:]))


def blur(a, sigma):
    return cv2.GaussianBlur(np.float32(a), (0, 0), max(0.15, sigma))


def expand(a, size, stride):
    # A subsampled pixel is at (i*stride,j*stride). cv2.resize uses a different origin.
    transform = np.float32([[stride, 0, 0], [0, stride, 0]])
    return cv2.warpAffine(
        a, transform, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def correspondence(p, z, stride):
    """Match normal neighbourhoods using depth to break ambiguous ties."""
    front, incoming = p.f, p.c
    inverse_depth = inverse(front, incoming, z, p.bgrid, p.sa)
    prior = grids(p, p.q)
    y, x, uv, velocity = sample_grid(p, z, stride=stride, mask=p.bgrid)
    shape = p.bgrid[::stride, ::stride].shape
    radius = p.span * incoming.scale * 0.018
    # Compare in the same frame and guard against hidden or grazing directions.
    reference = unit(blur(p.ob.normal, radius * 0.24)[y, x])
    directions = unit(blur(p.oa.normal, radius * 0.24)) @ np.float32(front.R @ incoming.R.T)
    hidden = np.maximum(0.0, sample(inverse_depth, uv[:, :2]) - uv[:, 2])
    incidence = reference @ np.float32(incoming.R @ front.R[2])
    wt = 1.0 / (1.0 + (hidden / (p.span * 0.04)) ** 2)
    wt *= ramp(-0.1, 0.24, incidence) * ramp(-0.04, 0.26, reference[:, 2])
    border = cv2.distanceTransform(np.uint8(p.mask), cv2.DIST_L2, 5)
    wt *= ramp(0, radius * 1.5, sample(border, uv[:, :2]))
    ys, xs = y // stride, x // stride
    grid = np.zeros(shape, "f")

    def window(a):
        grid[ys, xs] = a
        return blur(grid, max(0.5, radius / stride))[ys, xs]

    def full(a):
        grid[ys, xs] = a
        return expand(grid, z.shape[::-1], stride)

    support = np.maximum(0.05, window(wt))
    moves = np.linspace(-0.22 * p.span, 0.22 * p.span, 49, dtype="f")
    uv, velocity = np.float32(uv), np.float32(velocity)
    scores = []
    for dz in moves:
        q = uv + velocity * dz
        n = sample(directions, q[:, :2])
        chord = np.clip(2.0 - 2.0 * np.sum(reference * n, axis=1), 0.0, 2.0)
        dz0 = (sample(prior, q[:, :2]) - q[:, 2]) / (p.span * 0.11)
        scores.append(window(wt * (chord + 0.12**2 * np.minimum(4.0, dz0**2))) / support)
    score = np.stack(scores) + (0.15 * moves[:, None] / (p.span * 0.22)) ** 2
    k = score.argmin(0)
    j = np.arange(len(k))
    gain = score[len(moves) // 2] - score[k, j]
    left = score[np.maximum(0, k - 1), j]
    right = score[np.minimum(len(moves) - 1, k + 1), j]
    # Sub-sample minimum, bounded to this discrete search cell.
    offset = np.clip(
        0.5 * (left - right) / np.maximum(left + right - 2.0 * score[k, j], 1e-10), -0.5, 0.5
    )
    delta = moves[k] + offset * (moves[1] - moves[0])
    benefit = gain / (gain + 0.2**2)
    confidence = wt * benefit
    w = full(confidence) + 0.30 * full(wt * (1.0 - benefit)) + 0.05
    target = full(confidence * delta) / w
    edges = [
        (p.bgrid[a] & p.bgrid[b]) / (1.0 + ((z[a] - z[b]) * incoming.scale / 6.0) ** 4)
        for a, b in EDGES
    ]
    return z + solve(
        target, w / (incoming.scale * p.span * 0.012) ** 2, (0.0, 0.0), edges, iterations=25
    )


def integrate(p, z, *, length=0.029):
    """Propose a second solution that follows the measured tangent planes."""
    raw = p.incoming
    pitch = p.c.scale
    dx, dy, incidence = slope_map(p.c, z, p.ob.normal, 0.17)
    gradients, edges = [], []
    for field, (a, b) in zip((dx, dy), EDGES):
        tangent = 0.5 * (field[a] + field[b])
        both = p.bgrid[a] & p.bgrid[b]
        seen = raw["mask"][a] & raw["mask"][b]
        step = np.where(seen, raw["z"][b] - raw["z"][a], z[b] - z[a])
        weight = ramp(0.0, 0.17, np.minimum(incidence[a], incidence[b]))
        gradients.append(step + 0.95 * weight * (tangent - step))
        edges.append(both / (1.0 + (np.abs(step - tangent) * weight * pitch / 5.0) ** 4))
    return solve(z, p.bgrid / (pitch * p.span * length) ** 2, gradients, edges, iterations=25)


def range_normals(camera, z, y, x):
    """Normal of the continuous pinhole height field sampled on a regular sensor."""
    dy, dx = np.gradient(z)
    sx, sy = dx[y, x] * camera.scale, dy[y, x] * camera.scale
    k = getattr(camera, "inverse_distance", 0.0)
    nz = np.ones_like(sx)
    if k:
        xx, yy = (x - camera.center[0]) / camera.scale, (y - camera.center[1]) / camera.scale
        nz -= k * (z[y, x] - camera.offset[2] + xx * sx + yy * sy)
    return unit(np.stack([-sx, sy, nz], axis=1))


def discrepancy(p, z, stride):
    """Independent of feature identity. Include one cost for a hidden, formerly
    observable sample so disappearing a point is never a free perfect match.
    """
    f, c = p.f, p.c
    points = inverse(f, c, z, p.bgrid, p.sa)
    y, x, uv, _ = sample_grid(p, z, stride=stride, mask=p.bgrid)
    seen = sample(points, uv[:, :2]) - uv[:, 2] < 0.25
    a = unit(sample(p.oa.normal, uv[:, :2])) @ np.float32(f.R @ c.R.T)
    b = p.ob.normal[y, x]
    geometric = range_normals(c, z, y, x)

    def chord(n):
        return 2.0 * np.maximum(0.0, 1.0 - np.sum(n * b, axis=1))

    incidence = b @ np.float32(c.R @ f.R[2])
    mapping = np.where(seen, chord(a), 0.27**2 * np.maximum(incidence, 0.0) ** 2)
    d = (z[y, x] - p.incoming["raw"][y, x]) / (p.span * 0.10)
    energy = mapping + chord(geometric) + 0.2**2 * np.minimum(4.0, d * d)
    result = np.zeros_like(z[::stride, ::stride])
    result[y // stride, x // stride] = energy
    return result


def choose(p, z, proposals, stride, *, radius=0.048):
    """Choose one field per neighbourhood and propagate a smooth correction.

    Agreement is tested at fixed sensor positions. A tie keeps the initial
    estimate. Blend only the physical range adjustments, never the maps.
    """
    pitch = p.c.scale * p.span
    costs = np.stack(
        [blur(discrepancy(p, d, stride), pitch * radius / stride) for d in (z, *proposals)]
    )
    costs[1:] += 0.01
    choice = costs.argmin(0)
    result = z.copy()
    for i, proposal in enumerate(proposals, 1):
        alpha = blur(choice == i, 0.5 * pitch * radius / stride)
        result += expand(alpha, z.shape[::-1], stride) * (proposal - z)
    return result


def reconcile(p, z):
    stride = max(1, round(0.006 * p.span * p.c.scale))
    matched = correspondence(p, z, stride)
    # A wider integration radius can undo a broad false bulge at low sampling
    # density. Score both scales against the original observations.
    candidates = [matched, integrate(p, matched), integrate(p, matched, length=4 * 0.029)]
    return choose(p, z, candidates, stride)
