"""Preserve measured discontinuities on front rays hidden from the second camera."""

import numpy as np
from .turn import breaks
from .occlusion import Shadow
from .section import raster_camera
from .occluding_edges import restore
from .locks import rejected, Lock
import cv2
from base import unit

CODES = np.float32([-127.5, 127.5, 127.5])


def separate_samples(camera, mesh, limit=40.0):
    """Keep the original sample at each pixel. Change interpolation across an occlusion.

    Use the same discontinuity criterion as the first surface of the stereo
    solver. Always keep an incident face supporting each isolated sample.
    """
    q, t, n = mesh
    split = breaks(q, t, camera, limit=limit)
    return detached(mesh, split, camera.scale)


def detached(mesh, selection, scale):
    """Continue only the far layer behind a one-pixel discontinuity.

    The new vertices carry identical XY and normal codes. Face order and
    triangle count stay fixed so a later verification can compare exact
    first hits. Distinct indices stop the transition affecting tangents.
    """
    q, t, n = mesh
    if not selection.any():
        return mesh
    take = t[selection].copy()
    new = q[take].copy()
    lowest = new[:, :, 2].min(1)[:, None]
    reuse = new[:, :, 2] > lowest
    new[:, :, 2] = lowest - 2.2 / scale
    pos = new[reuse]
    code = n[take[reuse]]
    take[reuse] = len(q) + np.arange(len(code))
    out = t.copy()
    out[selection] = take
    return np.vstack([q, pos]), out, np.vstack([n, code])


def restore_unshared(f, mesh, stamp, views, span, *, level=16.0):
    """Separate mixed depths on the first scan outside paired visibility.

    Use only the first two scans. A different pose may later reveal the
    space between these layers. Do not invent a wall hidden from the second
    camera by connecting adjacent pixels from opposite sides of the gap.
    """
    q, t, n = mesh
    if len(views) != 2 or views[0][1] is not f or span <= 0:
        raise ValueError("Expected the original stereo observations")
    N = len(stamp[0])
    count = len(stamp[1])
    ix, iy = stamp[0][:, :2].astype(int).T
    shape = views[0][2].shape
    grid = np.zeros(shape, bool)
    grid[iy, ix] = True

    def gridval(values):
        d = np.zeros((*grid.shape, *values.shape[1:]), np.float32)
        d[iy, ix] = values
        return d

    z = gridval(q[:N, 2])
    raw = gridval(stamp[0][:, 2])
    nd = (gridval(stamp[2]) - 127.5) / CODES
    target, zone = restore(f, z, raw, grid, unit(nd), span)
    if not zone.any():
        return mesh
    locks = []
    seen = np.zeros(len(q), bool)
    # Reject every vertex of a face still seen in another sensor.
    for name, lens, dm in views[1:]:
        pos = lens.project(f.unproject(q))
        for factor in [1, 2]:
            dims = (np.array(dm.shape[::-1]) - 1) * factor + 1
            hit, _, d = raster_camera(
                lens, np.float32(pos) * np.float32([factor, factor, 1]), t, *dims
            )
            used = np.zeros(len(t), bool)
            used[hit[hit >= 0]] = True
            seen[t[used].ravel()] = True
            locks.append((factor, lens, Lock(name, lens, d, np.zeros_like(d, bool))))
    safe = gridval(~seen[:N]) > 0
    conf = cv2.distanceTransform(np.uint8(safe), cv2.DIST_L2, 5)
    free = zone & (conf > 1.0)
    # use a tapered window
    fade = np.clip((conf - 1.0) / max(2, span * f.scale * 0.006), 0.0, 1.0)
    shift = np.zeros(len(q), "f")
    shift[:N] = ((target - z) * fade)[iy, ix]
    moving = np.zeros(len(q), bool)
    moving[:N] = free[iy, ix]
    basefaces = t[:count]
    candidate = np.flatnonzero(moving[basefaces].any(axis=1))
    if not len(candidate):
        return mesh

    # Each rejected triangle vetoes its entire incidence neighbourhood. Never
    # keep a partial change if that would expose a previously hidden surface.
    for it in range(10):
        w = q.copy()
        w[moving, 2] += shift[moving]
        move = moving[basefaces[candidate]].any(axis=1)
        subset = candidate[move]
        part = basefaces[subset]
        if not len(subset):
            return mesh
        jump = np.zeros(len(t), bool)
        jump[subset] = np.ptp(w[part, 2], axis=1) * f.scale > level
        result = detached((w, t, n), jump, f.scale)
        u, v, m = result
        bad = np.zeros(len(part), bool)
        for factor, lens, rec in locks:
            ids, inv = np.unique(v[subset].ravel(), return_inverse=True)
            test = lens.project(f.unproject(u[ids]))
            test = np.float32(test) * np.float32([factor, factor, 1])
            bad |= rejected(test, inv.reshape(-1, 3), rec)
        # Exclude a change if another layer becomes visible from the first camera.
        shadow = Shadow(f, grid.shape[::-1], u, v[:count]).test(u, v[count:])

        if not bad.any() and not shadow.any():
            return result
        veto = np.zeros(shape, np.uint8)
        badids = part[bad].ravel()
        badids = badids[badids < N]
        veto[iy[badids], ix[badids]] = 1
        if shadow.any():
            ids = v[count:][shadow]
            for p in u[ids, :2]:
                x1, y1 = np.int32(np.floor(p.min(axis=0)))
                x2, y2 = np.int32(np.ceil(p.max(axis=0)))
                veto[max(0, y1) : y2 + 1, max(0, x1) : x2 + 1] = 1
        grow = min(13, 1 + it * 2)
        veto = cv2.dilate(veto, np.ones((grow, grow), "uint8"))
        moving[:N] &= ~veto[iy, ix].astype(bool)
    return mesh
