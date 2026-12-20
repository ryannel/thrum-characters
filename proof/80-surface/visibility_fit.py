"""One-sided distance to the volume behind a measured depth surface.

A depth map constrains free space, including the space in front of a
partially occluded layer. We sample its graph together with the walls
at depth jumps. Every violating vertex, including hidden ones, can leave
free space by going behind the current ray or by moving behind another
ray. Vertices already hidden in the reference have zero pressure.
"""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from base import unit, ramp
from depth.section import raster_camera
from depth.shell.outline import constraints
from depth.shell.surface import average, normals
from depth.shell.fairing import iterations, smooth
from depth.shell.normal_fit import scalar
from depth.shell.screen import differential


def samples(z, mask, step, metric):
    """Sample each observed layer once, closing only internal depth jumps.

    The return space is x and y in model units and z in weighted units.
    A foreground pixel owns the near half of a discontinuity. Never make
    a wall to an invalid pixel, even next to an internal missing sample.
    """
    if step <= 0 or metric <= 0 or z.shape != mask.shape:
        raise ValueError("Invalid ray grid")
    valid = mask & np.isfinite(z)
    y, x = np.nonzero(valid)
    samples = [np.column_stack([x * step, y * step, z[y, x] * metric])]
    for k in (0, 1):
        a, b = (
            [np.s_[1:, :], np.s_[:-1, :]] if k == 0 else [np.s_[:, 1:], np.s_[:, :-1]]
        )
        keep = valid[a] & valid[b]
        diff = np.where(keep, abs(z[a] - z[b]) * metric, 0.0)
        j, i = np.nonzero(diff > step)
        lo = np.minimum(z[a][j, i], z[b][j, i]) * metric
        rise = diff[j, i]
        count = np.ceil(rise / step).astype(int) - 1
        index = np.repeat(np.arange(len(count)), count)
        if not len(index):
            continue
        fraction = (np.arange(len(index)) + 1 - (np.cumsum(count) - count)[index]) / (
            count[index] + 1.0
        )
        samples.append(
            np.column_stack(
                [
                    (i[index] + 0.5 * (k == 1)) * step,
                    (j[index] + 0.5 * (k == 0)) * step,
                    lo[index] + fraction * rise[index],
                ]
            )
        )
    return np.concatenate(samples)


def distance(q, z, valid, step, metric):
    """Closest point on the observed free-space boundary, in camera coordinates."""
    y, x = np.rint(q[:, 1]).astype(int), np.rint(q[:, 0]).astype(int)
    if (
        not ((y >= 0) & (x >= 0) & (y < z.shape[0]) & (x < z.shape[1])).all()
        or not valid[y, x].all()
    ):
        raise ValueError("Unobserved ray")
    if len(q) == 0:
        return np.zeros_like(q)
    scale = np.array([step, step, metric])
    # At subpixel positions, a direct retreat along this ray is also
    # a candidate. It is exact for a flat field, including occluded points.
    direct = q.copy()
    direct[:, 2] = np.minimum(q[:, 2], z[y, x])
    cloud = samples(z, valid, step, metric)
    d, idx = cKDTree(cloud).query(q * scale)
    result = cloud[idx] / scale
    result[:, 2] = np.minimum(result[:, 2], q[:, 2])
    nearer = (
        np.linalg.norm((result - q) * scale, axis=1) < (q[:, 2] - direct[:, 2]) * metric
    )
    return np.where(nearer[:, None], result, direct)


def equations(
    v, t, n, e, span, *, pitch, metric, slack, band, margin, clip, hold, offset, focus
):
    c, m, sdf, z, target, reliable, _ = constraints(e, pitch * span)
    q = np.float32(c.project(v))
    face, _, d = raster_camera(c, q, t, *m.shape[::-1], exterior_only=True)
    mask = m & (reliable > 0.64) & np.isfinite(z)
    common = mask & (face >= 0)
    if not np.any(common):
        return None
    x, y = np.rint(q[:, :2]).astype(int).T
    h, w = m.shape
    sel = np.flatnonzero((x >= 0) & (x < w) & (y >= 0) & (y < h))
    sel = sel[mask[y[sel], x[sel]]]
    if not len(sel):
        return None
    # Relative depth may have an uncertain zero. One robust scalar for
    # the whole sensor, capped. This never changes the reported calibration.
    bias = (
        np.clip(np.median((d - z)[common]), -offset * span, offset * span)
        if offset
        else 0.0
    )
    z = z + bias
    ij = y[sel], x[sel]
    violation = q[sel, 2] - z[ij]
    seen = common[ij] & (np.abs(q[sel, 2] - d[ij]) < max(2.0 * pitch, 0.015) * span)
    local = target[ij]
    agreement = scalar(n[sel] @ c.R.T, local)
    protect = (
        seen
        * ramp(-0.2, 0.78, agreement)
        * ramp(2.5 * slack, 0.5 * slack, abs(violation) / span)
    )
    mass = ramp(slack, slack + band, violation / span)
    mass *= ramp(0.0, margin, sdf[ij] / (c.scale * span))
    if focus:
        # A discontinuity in either depth is evidence of competing
        # layers. Suppress pressure from an isolated flat range offset.
        width = 2 * max(1, int(round(c.scale * span * focus))) + 1
        delta = np.maximum(
            local_range(z, mask, width), local_range(d, face >= 0, width)
        )
        mass *= ramp(0.038, 0.19, delta[ij] / span)
    lock = hold * protect
    active = mass > 0.0001
    a = sel[active]
    p = q[a].astype("d")
    to = distance(p, z + slack * span, mask, 1.0 / c.scale, metric)
    inward = c.unproject(to) - v[a]
    length = np.linalg.norm(inward, axis=1)
    direction = unit(inward)
    bound = clip * span * np.tanh(length / (clip * span))
    H = direction[:, :, None] * direction[:, None, :] * mass[active, None, None]
    b = direction * (mass[active] * bound)[:, None]
    held = lock > 0.0001
    axis = unit(differential(c, q[sel[held]])[2])
    constraint = (np.eye(3) - axis[:, :, None] * axis[:, None, :]) * lock[
        held, None, None
    ]
    return (
        a,
        H,
        b,
        sel[held],
        constraint,
        dict(
            active=len(a),
            protected=int(held.sum()),
            offsetMm=float(bias),
            peakMm=float(length.max(initial=0.0)),
        ),
    )


def local_range(z, mask, width):
    kernel = np.ones((width, width), "uint8")
    upper = cv2.dilate(np.float32(np.where(mask, z, -1.0e9)), kernel)
    lower = cv2.erode(np.float32(np.where(mask, z, 1.0e9)), kernel)
    return np.maximum(0.0, upper - lower)


def refine(
    v,
    t,
    images,
    span,
    *,
    pitch=0.009,
    metric=0.65,
    slack=0.04,
    band=0.062,
    margin=0.084,
    clip=0.077,
    hold=0.86,
    offset=0.0,
    focus=0.055,
    front=2.0,
    oblique=0.84,
    poles=0.12,
    back=0.68,
    penalty=0.19,
    regularity=0.06,
    limit=0.054,
    gain=0.74,
):
    if (
        min(pitch, metric, slack, band, margin, clip, penalty, regularity, span, limit)
        <= 0
    ):
        raise ValueError("Invalid visibility correction")
    x = np.float32(v)
    n = normals(x, t)
    base = images[0].camera.R
    H = np.zeros((len(v), 3, 3), "f")
    b = np.zeros_like(x)
    stats = {}
    for i, e in enumerate(images):
        a, r, h = base @ e.camera.R[2]
        alpha = 1.0 + (oblique - 1.0) * 4 * a * a * h * h
        alpha *= 1.0 + (poles - 1.0) * r**6
        if not i:
            alpha = front
        elif h < -0.87:
            alpha = back
        alpha *= e.gain
        if alpha <= 0:
            continue
        row = equations(
            x,
            t,
            n,
            e,
            span,
            pitch=pitch,
            metric=metric,
            slack=slack,
            band=band,
            margin=margin,
            clip=clip,
            hold=hold,
            offset=offset,
            focus=focus,
        )
        if row is None:
            continue
        idx, u, g, j, k, stats[e.name] = row
        H[idx] += alpha * u
        H[j] += alpha * k
        b[idx] += alpha * g
    g = average(t, len(v))
    # Diffuse on the surface, never across empty space in a thin fold.
    k = iterations(v, t, regularity * span)
    fields = smooth(g, np.column_stack([H.reshape(-1, 9), b]), k)
    system = fields[:, :9].reshape(-1, 3, 3) + np.eye(3, dtype="f") * penalty
    delta = np.linalg.solve(system, fields[:, 9:, None])[:, :, 0]
    value = (
        gain
        * delta
        / np.hypot(1.0, np.linalg.norm(delta, axis=1)[:, None] / (span * limit))
    )
    return value, stats
