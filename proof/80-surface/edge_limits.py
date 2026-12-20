"""Preserve supported silhouettes and internal contours through a remesh.

A foreground width is a set of first hits. Compare the old and new width
on the same short section through the new apparent contour, using the
same layer threshold for both. Reclaim a lost interval only to the extent
that the reference supports it. A match in the new surface needs no change.
Motion propagates through the skin, never through an air gap.

Can also return width observations without a preceding surface. In that case
retain the position of well-matched rays while fitting the remaining ones.
"""

import cv2
import numpy as np
from depth.section import raster_camera
from depth.shell.screen import differential
from depth.shell.outline import constraints
from depth.shell.safety import safe
from depth.shell.turns import limit
from surface_motion import System, partition, interpolate, motion_jacobian
from rim_transport import curves, hits
from surface_motion import attach


def crossing(positions, foreground, known):
    """Nearest outward foreground exit, in the coordinates of the section.

    A measurement with no observed exit is ambiguous. A hole inside the
    measurement must not be confused with empty space.
    """
    pairs = foreground[:, :-1] & ~foreground[:, 1:] & known[:, :-1] & known[:, 1:]
    index = np.argmin(np.where(pairs, np.abs(positions), np.inf), axis=1)
    return np.where(pairs.any(axis=1), positions[index], np.nan)


def common_change(goal, old):
    """Use only the intersection of the two allowed intervals about zero."""
    return np.maximum(np.minimum(goal, old), 0.0) + np.minimum(
        np.maximum(goal, old), 0.0
    )


def sections(edge, outer, scale, span, now, source, old=None, *, reach, layer):
    radius = max(2, int(np.ceil(scale * span * reach)))
    step = np.arange(-radius, radius + 2) - 0.5
    x, y = (
        np.floor(
            edge.xy[:, None, :] + step[None, :, None] * edge.direction[:, None, :] + 0.5
        )
        .astype("i")
        .transpose(2, 0, 1)
    )
    pos = step[:-1] + 0.5
    h, w = source[0].shape
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    ij = np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)
    # A true silhouette must not drift out to the rim of a farther layer.
    # An interior foreground can end against a different, visible surface.
    depth = edge.near - np.where(outer, span * layer, 0.5 * edge.jump)

    def end(data):
        mask, z, measured = data
        present = mask[ij]
        known = ok if measured is None else ok & (~present | measured[ij])
        return crossing(pos, present & (z[ij] >= depth[:, None]), known)

    at = end(now)
    target = end(source)
    goal = target - at
    if old is not None:
        before = end(old)
        goal = common_change(goal, before - at)
    ok = np.isfinite(goal)
    return np.nonzero(ok)[0], goal[ok]


def read_order(e, shape, z, valid):
    if e.ordering is None:
        return z, valid > 0.5
    data = e.ordering
    mask = data.valid & np.isfinite(data.raw)

    def reduce(x):
        return cv2.resize(np.float32(x), shape[::-1], interpolation=cv2.INTER_AREA)

    part = reduce(mask)
    return reduce(np.where(mask, data.raw, 0.0)) / np.maximum(part, 0.001), part > 0.5


def view(
    eq,
    v,
    t,
    e,
    span,
    old,
    *,
    strength,
    pitch,
    reach,
    minimum,
    band,
    layer,
    rim,
    inner,
    width,
    frame=None,
):
    if frame is None:
        c, m, _, z, _, valid, _ = constraints(e, pitch * span)
    else:
        c, m, z, valid, f, uv, d = frame
    h, w = m.shape

    def render(p, tri):
        return raster_camera(c, np.float32(c.project(p)), tri, w, h, exterior_only=True)

    if frame is None:
        f, uv, d = render(v, t)
    visible = f >= 0
    edge, outer = curves(d, visible, c, span, minimum=minimum, band=band)
    if not len(edge.xy):
        return {}
    previous = None
    if old is not None:
        prev, _, range_old = render(*old)
        previous = prev >= 0, range_old, None
    depth, mask = read_order(e, m.shape, z, valid)
    i, gap = sections(
        edge,
        outer,
        c.scale,
        span,
        (visible, d, None),
        (m, depth, mask),
        previous,
        reach=reach,
        layer=layer,
    )
    if not len(i):
        return dict(total=len(outer), used=0)
    y, x = hits(edge, i, f, d)
    q = np.column_stack([x, y, d[y, x]])
    tri = t[f[y, x]]
    label, delta = attach(eq.part, c, q, tri, uv[y, x])
    du, dv, _ = differential(c, q)
    axis = du * edge.direction[i, :1] + dv * edge.direction[i, 1:]
    norm = np.maximum(0.00001, np.linalg.norm(axis, axis=1))
    row = motion_jacobian(delta, axis / norm[:, None])
    shift = gap / norm
    mass = strength * edge.area[i] * np.where(outer[i], rim, inner) / eq.part.size
    mass /= np.hypot(1.0, shift / (width * span))
    eq.add(label, row, shift / eq.part.size, mass)
    return dict(
        total=len(outer),
        used=len(i),
        rim=int(outer[i].sum()),
        advances=int((shift > 0).sum()),
        retreats=int((shift < 0).sum()),
        mean=float(np.mean(abs(shift))),
        max=float(np.max(abs(shift))),
    )


def recover(
    v,
    t,
    images,
    span,
    *,
    old=None,
    cell=0.094,
    pitch=0.0065,
    reach=0.142,
    minimum=0.095,
    band=0.024,
    layer=0.32,
    rim=1.0,
    inner=0.72,
    front=1.5,
    poles=0.4,
    width=0.055,
    blend=0.62,
    stiffness=0.48,
    bending=0.62,
    damping=0.068,
    clip=0.046,
):
    if (
        min(span, cell, pitch, reach, minimum, band, layer, width, clip) <= 0
        or min(front, poles, rim, inner) < 0
    ):
        raise ValueError("Invalid contour protection")
    part = partition(v, t, cell * span)
    eq = System(part)
    log = {}
    for i, e in enumerate(images):
        gain = e.gain * (
            front
            if i == 0
            else 1.0 - (1.0 - poles) * (e.camera.R[2] @ images[0].camera.R[1]) ** 2
        )
        log[e.name] = view(
            eq,
            v,
            t,
            e,
            span,
            old,
            strength=gain,
            pitch=pitch,
            reach=reach,
            minimum=minimum,
            band=band,
            layer=layer,
            rim=rim,
            inner=inner,
            width=width,
        )
    sol, report = eq.solve(stiffness=stiffness, bending=bending, damping=damping)
    dx = interpolate(v, t, part, sol, blend)
    length = np.linalg.norm(dx, axis=1)
    dx *= np.minimum(1.0, clip * span / np.maximum(length, 1.0e-10))[:, None]
    return dx, dict(views=log, solver=report, samples=eq.samples, initial=eq.residual)


def preserve(old, v, t, images, span, *, repeats=1, **settings):
    """Apply the usual deformation, orientation and intersection guards."""
    log = []
    p = v.astype(float)
    for _ in range(repeats):
        dx, metrics = recover(p, t, images, span, old=old, **settings)
        dx, metrics["limited"] = limit(p, t, dx, angle=74, spread=5)
        out, check = safe(p, t, dx)
        metrics["protected"] = check
        metrics["move"] = np.percentile(
            np.linalg.norm(out - p, axis=1), [50, 95, 100]
        ).tolist()
        log.append(metrics)
        p = out
    return p, log
