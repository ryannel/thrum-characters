"""Resolve unsupported depth ramps before fixing the second projection.

Every observation remains on its original sensor. Only the range along a
first-view ray can move. A foreshortened triangle alone is not evidence for
a cut. Test it against directions and distances in the incoming view too.
"""

import cv2
import numpy as np
from base import unit, ramp
from raster import sample
from .contacts import grids
from .membrane import solve
from .overlap import slope_map
from .reconcile import EDGES
from .registration import distance
from .section import raster_camera

# Same sign convention as the exported vertex normal bytes.
_CODES = np.float32([-127.5, 127.5, 127.5])


def conflicting_faces(p, q, split, z, *, foreshortening=6.0, chord=0.30):
    """Separate an occluding strip only if both observations contradict it.

    Derivative and depth tolerances are expressed as ratios of detector
    samples. The chord is Euclidean distance on the unit sphere. Require
    two independent positions along the stretched edge to disagree. A true
    plane at a grazing angle is retained. An unobserved far layer cannot
    vote for a cut.
    """
    height = np.ptp(q[p.tri, 2], axis=1) * p.f.scale
    candidates = np.flatnonzero((height > foreshortening) & ~split)
    if not len(candidates):
        return split
    faces = p.tri[candidates]
    points = q[faces]
    world = p.f.unproject(points)
    g = unit(np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0]))
    directions = unit((p.n[faces].astype("f") - 127.5) / _CODES) @ p.f.R
    similarity = np.sum(g[:, None] * directions, axis=2)
    variation = np.linalg.norm(np.ptp(directions, axis=1), axis=1)
    first = (np.median(similarity, axis=1) < 1 - 0.5 * chord**2) | (variation > chord)
    uv = p.c.project(world)
    extent = np.linalg.norm(np.ptp(uv[:, :, :2], axis=1), axis=1)
    eligible = first & (extent > 0.5 * foreshortening)
    if not eligible.any():
        return split
    samples = np.arange(len(candidates))
    start = samples, np.argmin(points[:, :, 2], axis=1)
    end = samples, np.argmax(points[:, :, 2], axis=1)
    votes = np.zeros(len(candidates), dtype="uint8")
    measured = np.float32(p.domain & (np.sum(p.ob.normal**2, axis=2) > 0.5))
    for t in (0.2, 0.5, 0.8):
        xy = p.c.project(world[start] * (1 - t) + world[end] * t)
        pix = xy[:, :2]
        target = unit(sample(p.ob.normal, pix)) @ p.c.R
        old = unit(directions[start] * (1 - t) + directions[end] * t)
        geometry_error = np.linalg.norm(target - g, axis=1)
        map_error = np.linalg.norm(target - old, axis=1)
        hidden = (sample(z, pix) - xy[:, 2]) * p.c.scale >= 2.0
        valid = (sample(measured, pix) > 0.95) & ~hidden
        valid &= (pix[:, 0] >= 0) & (pix[:, 1] >= 0) & (pix[:, 0] < p.w - 1) & (pix[:, 1] < p.h - 1)
        votes += valid & (geometry_error > chord) & ((map_error > chord) | (variation > chord))
    result = split.copy()
    result[candidates[eligible & (votes >= 2)]] = True
    return result


def shared_tangents(p, q, mesh, *, length=0.016):
    """Fit the two tangent estimates on front rays between locked boundaries.

    Differentiate in the first camera frame. The second view supplies
    additional evidence only where both see the same surface. Protect
    measured silhouettes, steps and the transition to new material. Rebuild
    the latter against this result before applying every visibility test.
    """
    uv = p.c.project(p.f.unproject(mesh[0]))
    h, _, d = raster_camera(p.c, uv, mesh[1], p.w, p.h)
    common = (h >= 0) & (h < len(p.tri)) & p.domain
    if not common.any():
        return q
    outer = cv2.dilate(np.uint8((h >= len(p.tri)) & p.domain), np.ones((3, 3), "uint8"))
    projected = p.c.project(p.f.unproject(q))
    xy = projected[:, :2]

    def grid(v):
        out = np.zeros((*p.grid.shape, *v.shape[1:]), "f")
        out[p.y, p.x] = v
        return out

    def pull(field):
        return grid(sample(field, xy))

    margin = pull(distance(common))
    difference = pull(np.where(h >= 0, d, -1.0e4)) - grid(projected[:, 2])
    border = cv2.distanceTransform(np.uint8(p.grid), cv2.DIST_L2, 5)
    lock = (border <= 1.5) | (abs(margin) < 2.0) | (pull(np.float32(outer)) > 0.0)
    incoming = pull(p.ob.normal)
    primary = p.oa.normal
    secondary = unit(incoming @ np.float32(p.c.R @ p.f.R.T))
    front = grids(p, q)
    pitch = p.f.scale
    _, _, inc = slope_map(p.f, front, primary, 0.16)
    overlap = ramp(0.1, 0.45, incoming[:, :, 2]) * ramp(1.0, 10.0, margin)
    overlap *= np.exp(-((difference * p.c.scale / 3.0) ** 2))
    overlap /= 1.0 + (np.sum((primary - secondary) ** 2, axis=2) / 0.4) ** 2
    weight = ramp(0.1, 0.65, inc)
    target = unit(primary * weight[:, :, None] + secondary * overlap[:, :, None])
    dx, dy, cos = slope_map(p.f, front, target, 0.2)
    fidelity = p.grid / (length * p.span * pitch) ** 2
    links, gradients = [], []
    for (a, b), g in zip(EDGES, (dx, dy), strict=True):
        current = front[b] - front[a]
        tangent = 0.5 * (g[a] + g[b])
        use = p.grid[a] & p.grid[b]
        factor = ramp(0.1, 0.3, np.minimum(cos[a], cos[b]))
        power = np.minimum(
            1.0, np.minimum(weight[a], weight[b]) + 0.4 * np.minimum(overlap[a], overlap[b])
        )
        error = (current - tangent) * pitch
        gradients.append(current + power * factor * (tangent - current))
        links.append(use / (1.0 + (error / 3.0) ** 4))
        step = use & ((abs(error) > 4.0) | (abs(current) * pitch > 6.0))
        lock[a] |= step
        lock[b] |= step
    fidelity[lock] = 1.0e3
    fidelity *= 1 + 0.45 * overlap
    out = solve(front, fidelity, gradients, links, iterations=32)
    out[lock] = front[lock]
    result = q.copy()
    result[:, 2] = out[p.y, p.x]
    return result
