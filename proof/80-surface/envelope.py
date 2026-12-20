"""Motion of the *same surface* at external and internal occlusions.

Measure distance outside a silhouette on all layers, including hidden ones.
Let the actual first hit expand into a missed silhouette, and let an internal
occluder move in the image only where its depth transition is supported.
Integrate in surface coordinates so a narrow air gap is never a shortcut.
"""

import cv2
import numpy as np

from base import unit, ramp
from raster import sample
from depth.section import raster_camera
from depth.shell.screen import differential
from depth.shell.occluding import outline
from depth.shell.outline import constraints
from depth.registration import distance as signed_distance
from surface_flow import walk, heat, moments, velocity, distribute


def outer_pressure(p, distance, unit_scale, *, width, slack, clip, rendered=None):
    """Minimum motion to move an exterior point inside a camera cone.

    A sample in the measured volume cannot be pulled toward a hidden edge.
    The half-pixel correction places the boundary between the two pixel
    centres used by the discrete Euclidean distance transform.
    """
    if min(width, clip, unit_scale) <= 0 or slack < 0:
        raise ValueError("Invalid contour scale")
    if len(p) == 0:
        return np.zeros((0, 2), "f"), np.zeros(0, "f"), np.zeros(0, "f")
    # Subtract the same subpixel footprint on the rendered mask.
    # This includes the uncovered half-pixel at a self-consistent rim.
    centre = -0.5 if rendered is None else np.minimum(-0.5, sample(rendered, p))
    gap = np.maximum(0.0, centre - sample(distance, p) - slack * unit_scale)
    low = cv2.GaussianBlur(distance, (0, 0), max(0.64, width * unit_scale))
    gradient = np.column_stack(
        [sample(cv2.Sobel(low, cv2.CV_32F, k, 1 - k, scale=0.125), p) for k in (1, 0)]
    )
    length = np.linalg.norm(gradient, axis=1)
    strength = ramp(0.06, 0.61, length) * ramp(0.0, width * unit_scale, gap)
    return unit(gradient), clip * np.tanh(gap / (clip * unit_scale)), strength


def jump_positions(z, mask, scale, *, minimum, radius):
    """Subpixel position, outward gradient, foreground pixel, drop, arc length."""
    good = mask & np.isfinite(z)

    def blur(a):
        return cv2.GaussianBlur(np.float32(a), (0, 0), max(0.65, radius * scale))

    estimate = blur(np.where(good, z, 0.0)) / np.maximum(0.00001, blur(good))
    g = np.stack(
        [-cv2.Sobel(estimate, cv2.CV_32F, k, 1 - k, scale=0.125) for k in (1, 0)],
        axis=2,
    )
    for k in (0, 1):
        a, b = (np.s_[:, :-1], np.s_[:, 1:]) if not k else (np.s_[:-1, :], np.s_[1:, :])
        height = z[a] - z[b]
        ij = np.where(good[a] & good[b] & (abs(height) > minimum))
        if not len(ij[0]):
            continue
        p = np.column_stack(ij[::-1]).astype("f")
        near = p.astype(int)
        near[:, k] += height[ij] < 0
        p[:, k] += 0.5
        grad = unit(g[a][ij] + g[b][ij])
        arc = np.maximum(0.0, grad[:, k] * np.sign(height[ij])) / scale
        yield p, grad, tuple(near[:, ::-1].T), abs(height[ij]), arc


def crossing(p, axis, z, valid, size, jump, *, radius, reach, accept):
    """Search *along* the model edge normal for one compatible step.

    Work on differences so a camera-wide depth bias cannot move the edge.
    Subtract the contrast of the flanks to reject unbroken sloping planes.
    Preserve the gap if no supported orientation exists.
    """
    if not len(p):
        return np.empty(0, "f"), np.empty(0, "f")
    s = max(0.8, size * radius)
    r = max(2, int(round(size * reach)))
    k = max(2, int(round(2.2 * s)))
    steps = np.arange(-r - 3 * k, r + 3 * k + 1, dtype="f")
    pos = p[:, None] + axis[:, None] * steps[None, :, None]
    line = sample(np.where(valid, z, 0.0).astype("f"), pos)
    ok = sample(np.float32(valid), pos) > 0.999
    h, w = z.shape
    ok &= (
        (pos[:, :, 0] > 0.0)
        & (pos[:, :, 1] > 0.0)
        & (pos[:, :, 0] < w - 1)
        & (pos[:, :, 1] < h - 1)
    )
    left, start, end, right = (
        slice(a, a + 2 * r + 1) for a in (0, 2 * k, 4 * k, 6 * k)
    )
    step = line[:, start] - line[:, end]
    slope = 0.5 * (
        abs(line[:, left] - line[:, start]) + abs(line[:, end] - line[:, right])
    )
    prefix = np.pad(np.cumsum(~ok, axis=1), ((0, 0), (1, 0)))
    support = (prefix[:, 6 * k + 1 :] - prefix[:, : 2 * r + 1]) == 0
    fraction = np.maximum(0.0, step - slope) / np.maximum(jump[:, None], 1.0e-6)
    weight = np.where(support, ramp(0.15 * accept, accept, fraction), 0.0)
    # Use the peak derivative for location inside the wider matched window.
    g = (line[:, 3 * k - 1 : -3 * k - 1] - line[:, 3 * k + 1 : -3 * k + 1]) * 0.5
    kstep = steps[3 * k : -3 * k]
    score = weight * np.maximum(0.0, g) * np.exp(-0.5 * (kstep / (reach * size)) ** 2)
    # A local centroid avoids discrete jumps between adjacent equal maxima.
    peak = np.argmax(score, axis=1)
    near = np.abs(np.arange(2 * r + 1)[None, :] - peak[:, None]) <= s
    mass = np.where(near, score, 0.0)
    delta = (mass @ kstep) / np.maximum(mass.sum(1), 1.0e-9)
    strength = weight[np.arange(len(p)), peak] * (mass.sum(1) > 0.0)
    return delta / size, strength * np.exp(-0.5 * (delta / (reach * size)) ** 2)


def axis3(c, p, d, gradient):
    q = np.column_stack([p, d])
    u, v, _ = differential(c, q)
    return (u * gradient[:, 0, None] + v * gradient[:, 1, None]) / c.scale


def sample_view(
    v,
    t,
    image,
    span,
    *,
    pitch,
    band,
    margin,
    clip,
    outer,
    returning,
    inner,
    drop,
    search,
    accept,
    slack,
):
    c, mask, sdf, z, target, reliable, _ = constraints(image, pitch * span)
    q = np.float32(c.project(v))
    h, bar, d = raster_camera(c, q, t, *mask.shape[::-1], exterior_only=True)
    visible = h >= 0
    size = c.scale * span
    answer = np.zeros((len(v), 9), "f")

    def vote(p, axis, ij, want, weight):
        keep = (weight > 0.0) & visible[ij]
        if not keep.any():
            return
        sel = tuple(x[keep] for x in ij)
        a = axis3(c, p[keep], d[sel], axis[keep])
        b = clip * span * np.tanh(want[keep] / clip)
        m = moments(a[:, None], b[:, None], weight[keep, None])
        distribute(answer, t[h[sel]], bar[sel], m)

    nout = nedges = njump = 0
    if image.silhouette and outer:
        uv = q[:, :2]
        ix = np.flatnonzero(
            (uv[:, 0] > 1)
            & (uv[:, 1] > 1)
            & (uv[:, 0] < mask.shape[1] - 2)
            & (uv[:, 1] < mask.shape[0] - 2)
        )
        if len(ix):
            ix = ix[sample(sdf, uv[ix]) < -0.5 - slack * size]
        if len(ix):
            g, b, w = outer_pressure(
                uv[ix],
                sdf,
                size,
                width=band,
                slack=slack,
                clip=clip,
                rendered=signed_distance(visible),
            )
            a = axis3(c, uv[ix], q[ix, 2], g)
            # Per-vertex density. A visible silhouette has one sample per
            # unit arc, whereas volume constraints are per unit area.
            answer[ix] += moments(a[:, None], b[:, None] * span, w[:, None] * outer)
            nout = len(ix)
    if image.silhouette and returning and visible.any():
        line = outline(visible, d, c.scale, radius=max(0.7, band * size))
        p = line.xy
        if len(p):
            lo = np.floor(p).astype(int)
            hi = np.ceil(p).astype(int)
            ij = tuple(
                np.where(visible[tuple(lo[:, ::-1].T)][:, None], lo, hi)[:, ::-1].T
            )
            dist = sample(sdf, p)
            # At the midpoint of a correctly matched pixel pair this is zero.
            dist = np.sign(dist) * np.maximum(0.0, abs(dist) - slack * size)
            weight = (
                returning * span * line.area / np.hypot(1.0, dist / (size * search))
            )
            vote(p, line.direction, ij, dist / size, weight)
            nedges = len(dist)
    if inner:
        valid = mask & (reliable > 0.56) & np.isfinite(z)
        for p, axis, ij, jump, arc in jump_positions(
            d, visible, c.scale, minimum=drop * span, radius=band * span
        ):
            off, trust = crossing(
                p, axis, z, valid, size, jump, radius=band, reach=search, accept=accept
            )
            # The grid location of this line can differ from its own
            # contrast peak on an inclined, foreshortened footprint.
            origin, _ = crossing(
                p,
                axis,
                d,
                visible,
                size,
                jump,
                radius=band,
                reach=search,
                accept=accept,
            )
            off -= origin
            weight = arc * span * inner * trust * ramp(drop, 2.0 * drop, jump / span)
            weight *= ramp(0.2 * margin, margin, sample(sdf, p) / size)
            vote(p, axis, ij, off, weight)
            njump += int(np.sum(weight > 0.0))
    return answer, (nout, nedges, njump)


def refine(
    v,
    t,
    images,
    span,
    *,
    pitch=0.008,
    band=0.015,
    margin=0.055,
    clip=0.077,
    slack=0.003,
    outer=1.0,
    returning=0.16,
    inner=0.16,
    drop=0.083,
    search=0.123,
    accept=0.54,
    front=1.5,
    back=1.0,
    oblique=0.56,
    poles=0.08,
    sigma=0.092,
    limit=0.052,
    gain=0.79,
    hold=0.072,
    ridge=0.2,
    ease=0.033,
    motion=None,
    equations=False,
):
    if (
        min(pitch, band, margin, clip, drop, search, accept, span, sigma, limit, ridge)
        <= 0
    ):
        raise ValueError("Invalid camera scale")
    if (
        min(
            slack,
            outer,
            returning,
            inner,
            front,
            back,
            oblique,
            poles,
            gain,
            hold,
            ease,
        )
        < 0
    ):
        raise ValueError("Invalid weight")
    graph = walk(v, t)
    if motion:
        from surface_flow import observe
        from depth.shell.surface import normals

        n = normals(v, t)
    base = images[0].camera.R
    acc = np.zeros((len(v), 9), "f")
    stats = {}
    for i, e in enumerate(images):
        x, y, z = base @ e.camera.R[2]
        side = ramp(0.72, 0.975, abs(x))
        weight = (1.0 - side) * oblique + side
        if not i:
            weight = front
        elif z < -0.9:
            weight = back
        elif abs(y) > 0.68:
            weight = poles
        weight *= e.gain
        if weight <= 0:
            continue
        row, counts = sample_view(
            v,
            t,
            e,
            span,
            pitch=pitch,
            band=band,
            margin=margin,
            clip=clip,
            outer=outer * graph[1],
            returning=returning,
            inner=inner,
            drop=drop,
            search=search,
            accept=accept,
            slack=slack,
        )
        if motion:
            # One system for width, visible range and anchored directions.
            # Moving a boundary must pay for any good correspondences it loses.
            params = dict(
                spacing=0.022,
                blur=0.024,
                robust=0.098,
                options={},
                flow=0.7,
                along=0.48,
                across=0.76,
                depth=0.123,
                contrast=0.0,
                rim=0.0,
                edge=0.069,
                hold=0.043,
            )
            params.update(motion)
            row += observe(v, t, n, e, span, pitch=pitch, margin=margin, **params)
        acc += row * weight
        stats[e.name] = counts
    data = heat(graph, acc / graph[1], sigma * span)
    data[:, :3] += hold
    if equations:
        return data, stats
    speed = velocity(data, ridge, limit * span)
    return gain * heat(graph, speed, ease * span), dict(samples=stats)
