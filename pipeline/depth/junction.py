"""Reconcile the free depth of an added range patch with its measured neighbours.

Only vertices from the added camera can move, and only along its own rays.
All earlier positions, normal samples and triangle indices remain immutable.
"""

import cv2
import numpy as np

from base import unit, ramp
from raster import interp
from .locks import History, rejected
from .membrane import solve
from .occlusion import Shadow
from .overlap import slope_map
from .reconcile import EDGES
from .section import raster_camera


def _correction(camera, z, incoming, prior, measured, field, grid, new, old, span):
    """Integrate corrections across patch edges, including the hidden overlap."""
    pitch = camera.scale
    tangent = unit(incoming + 0.6 * field)
    dx, dy, inc = slope_map(camera, z, tangent, 0.18)
    power = np.zeros_like(z)
    contact = np.zeros_like(z)
    links = []
    gradients = []
    for (a, b), g in zip(EDGES, (dx, dy), strict=True):
        slope = 0.5 * (g[a] + g[b])
        jump = (measured[b] - measured[a] - slope) * pitch
        diff = z[b] - z[a]
        change = np.linalg.norm(incoming[a] - incoming[b], axis=2)
        # A step in both observations may be an occlusion. Do not extend
        # the previous layer's slope through it.
        edge = 1.0 / (1.0 + (jump / 4.0) ** 4 + (change / 0.5) ** 4)
        links.append((grid[a] & grid[b]) * edge / (1.0 + ((diff - slope) * pitch / 4.0) ** 4))
        reliability = ramp(0.1, 0.45, np.minimum(inc[a], inc[b]))
        gradients.append(0.95 * (slope - diff) * reliability)
        for left, right, sign in ((a, b, -1.0), (b, a, 1.0)):
            adjacent = new[left] & old[right] & grid[left]
            target = prior[right] + sign * slope - z[left]
            weight = adjacent * edge * 0.06 / (1.0 + (target / (span * 0.018)) ** 4)
            power[left] += weight
            contact[left] += weight * target
    fidelity = np.where(grid, 1.0 / max(1.0, 0.015 * span * pitch) ** 2, 1.0e4) + power
    y, x = np.nonzero(grid)
    box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]

    def edges(v):
        return v[0][box][:, :-1], v[1][box][:-1, :]

    delta = solve(
        contact[box] / fidelity[box], fidelity[box], edges(gradients), edges(links), iterations=36
    )
    out = np.zeros_like(z)
    bound = 0.024 * span
    out[box] = np.clip(delta, -bound, bound)
    return out


def _protect(first, cam, base, mesh, history, count, rays, indices, motion):
    """Back off on every offending triangle, never delete it to improve a score."""
    q, t, n = mesh
    added = q[len(base[0]) :]
    tri = np.int32(t[len(base[1]) :]) - len(base[0])
    if not len(tri) or tri.min() < 0 or tri.max() >= len(added):
        raise ValueError("Expected an independent patch")
    shape = indices.shape
    shadow = Shadow(first, history.locks[0].depth.shape[::-1], base[0], base[1][:count])
    locks = list(history.locks[1:])
    for obs in history.locks[1:]:
        high = History(first)
        camera = obs.camera.resample(2.0, origin=(0.5, 0.5))
        size = tuple((np.array(obs.depth.shape) - 1) * 2 + 1)
        high.accept(obs.name, camera, *base[:2], np.zeros(size, bool))
        locks.extend(high.locks)
    uv = rays.copy()
    scale = np.full(len(rays), 0.9, "f")
    source, _, _ = raster_camera(cam, np.float32(rays), tri, *shape[::-1])
    y, x = np.nonzero(indices >= 0)
    ids = indices[y, x]
    unity = np.ones(shape, "f")
    for it in range(18):
        uv[:, 2] = rays[:, 2] + motion * scale
        pos = np.float32(first.project(cam.unproject(uv)))
        fixed = (scale < 1.0e-5) | (abs(motion) * cam.scale < 1.0e-5)
        pos[fixed] = added[fixed]
        block = shadow.test(pos, tri)
        world = first.unproject(pos)
        for obs in locks:
            block |= rejected(obs.camera.project(world), tri, obs)
        if not block.any():
            # A change in the last float32 bit can put a silhouette sample
            # just outside its triangle. Retest the actual stored positions.
            hit, _, _ = raster_camera(cam, np.float32(cam.project(world)), tri, *shape[::-1])
            lost = (hit < 0) & (source >= 0)
            if not lost.any():
                return np.vstack([base[0], pos]), t, n
            block[source[lost]] = True
        touched = np.unique(tri[block].ravel())
        scale[touched] *= 0.5 if it < 3 else 0.0
        if it < 3 or it % 4 == 3:
            unity[y, x] = scale[ids]
            local = cv2.erode(unity, np.ones((3, 3), "uint8"))
            if it < 3:
                local = cv2.GaussianBlur(local, (0, 0), 1.5)
            scale[ids] = np.minimum(scale[ids], local[y, x])
    return mesh


def settle(first, cam, base, mesh, history, count, domain, measured, normals, span):
    """Preserve old visibility and all covered rays through the new camera."""
    q, t, rgb = mesh
    if len(t) == len(base[1]):
        return mesh
    projected = cam.project(first.unproject(q))
    hit, bar, prior = raster_camera(cam, np.float32(projected), t, *domain.shape[::-1])
    new = (hit >= len(base[1])) & domain
    old = (hit >= 0) & (hit < len(base[1])) & domain
    if not (old & cv2.dilate(np.uint8(new), np.ones((3, 3), "uint8")).astype(bool)).any():
        return mesh
    rays = projected[len(base[0]) :]
    x, y = np.int32(np.rint(rays[:, :2])).T
    exact = np.max(abs(rays[:, :2] - np.c_[x, y]), axis=1) < 0.01
    ids = np.flatnonzero(
        exact & (y >= 0) & (y < domain.shape[0]) & (x >= 0) & (x < domain.shape[1])
    )
    if not len(ids):
        return mesh
    indices = np.full(domain.shape, -1, "i")
    indices[y[ids], x[ids]] = ids
    grid = indices >= 0
    z = np.zeros_like(prior)
    z[grid] = rays[indices[grid], 2]
    field = np.zeros_like(normals, "f")
    visible = old | new
    codes = interp(rgb, t, hit[visible], bar[visible])
    field[visible] = ((codes - 127.5) / np.float32([-127.5, 127.5, 127.5])) @ first.R @ cam.R.T
    shift = _correction(cam, z, normals, prior, measured, field, grid, new, old, span)
    motion = np.zeros(len(rays), "f")
    motion[indices[grid]] = shift[grid]
    if not np.any(abs(motion) * cam.scale > 1.0e-5):
        return mesh
    return _protect(first, cam, base, mesh, history, count, rays, indices, motion)
