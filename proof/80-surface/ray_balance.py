"""Broad range correction with two measured directions per camera.

At a fixed pixel the change of depth is n·velocity / n·ray. The same
point can move in the image. Let a strong measured gradient constrain
that movement in its observable direction only. Solve both equations
and the outline together with a smooth field in object space. No depths,
image coordinates, intrinsics or extrinsics are updated by this module.
"""

import numpy as np
from base import unit, ramp
from depth.shell.screen import differential, lowpass, structure
from depth.shell.occluding import outline, match_outline
from depth.shell.match import raster_normals
from depth.shell.normal_fit import scalar
from depth.shell.outline import constraints
from depth.shell.surface import normals
from transport import solve


def range_rows(n, ray, dz, span, *, robust, incidence):
    """Truncated point-plane equations. Discard singular grazing rays."""
    if min(span, robust, incidence) <= 0:
        raise ValueError("Invalid range units")
    cosine = scalar(n, ray)
    a = n / np.maximum(incidence, cosine[:, None])
    slack = robust * span
    strength = ramp(0.0, incidence, cosine) / np.hypot(1.0, dz / slack)
    return a, slack * np.tanh(dz / slack), strength


def rows(
    v,
    t,
    n,
    image,
    span,
    *,
    pitch,
    stride,
    band,
    margin,
    robust,
    incidence,
    rim,
    detail,
    hold,
    offset,
    primary,
):
    c, m, sdf, z, target, reliable, _ = constraints(image, pitch * span)
    actual, seen, d = raster_normals(c, m.shape[::-1], v, t, n, exterior_only=True)
    visible = m & (reliable > 0.56) & seen
    size = span * c.scale
    delta = max(1, int(round(stride * size)))
    start = delta // 2
    ij = tuple(start + i * delta for i in np.where(visible[start::delta, start::delta]))
    y, x = ij
    if len(x):
        q = np.column_stack([x, y, d[ij]])
        p = c.unproject(q)
        gu, gv, ray = differential(c, q)
        area = delta**2 / np.maximum(1.0e-7, np.linalg.norm(np.cross(gu, gv), axis=1))
        du, dv = gu / c.scale, gv / c.scale
        scale = span * robust
        sigma = max(0.67, size * band)
        # Stabilise first derivatives in noisy skin, in model units.
        mean = unit(lowpass(actual, seen, sigma)[ij])
        projected = mean @ c.R
        dz = z[ij] - d[ij]
        gradient, residual, confidence = range_rows(
            projected, ray, dz, span, robust=robust, incidence=incidence
        )
        confidence *= ramp(0.0, margin, sdf[ij] / size)
        confidence *= 0.12 + 0.88 * ramp(-0.25, 0.78, scalar(actual[ij], target[ij]))
        confidence *= ramp(-0.11, 0.4, target[ij][:, 2])
        ux, uy, shift, trust = structure(actual, target, visible, sigma, ij)
        a = ux[:, None] * du + uy[:, None] * dv
        b = -uy[:, None] * du + ux[:, None] * dv
        # A measured line gives only its across-line direction. Smooth
        # material has a weak positional prior on the current solution.
        bound = scale * 0.5
        observed = bound * np.tanh((shift / c.scale) / bound)
        response = trust / (trust + hold / max(1.0e-6, detail))
        values = np.column_stack(
            [residual, observed * offset * response, np.zeros(len(x))]
        )
        axes = np.stack([gradient, a, b], axis=1)
        w = np.column_stack(
            [
                confidence,
                primary * (hold + detail * trust),
                np.full(len(x), primary * hold),
            ]
        )
        yield p, axes, values, area[:, None] * w
    if rim and image.silhouette:
        pair = match_outline(
            outline(seen, d, c.scale),
            outline(m, z, c.scale),
            c,
            span,
            reach=2.0 * robust,
            limit=robust,
        )
        if pair is not None:
            p, axis, gap, weight = pair
            w = np.zeros((len(p), 3))
            w[:, 0] = weight * rim * span
            yield (
                p,
                np.repeat(axis[:, None, :], 3, axis=1),
                np.repeat(gap[:, None], 3, axis=1),
                w,
            )


def refine(
    v,
    t,
    images,
    span,
    *,
    pitch=0.012,
    stride=0.043,
    band=0.033,
    margin=0.078,
    robust=0.068,
    incidence=0.51,
    rim=0.18,
    detail=2.2,
    hold=0.081,
    offset=0.17,
    sigma=0.194,
    penalty=0.086,
    limit=0.052,
    gain=0.87,
    front=2.5,
    transverse=1.0,
    oblique=0.56,
    poles=0.095,
    back=1.0,
    carrier=None,
):
    if (
        min(pitch, stride, band, margin, robust, incidence, sigma, penalty, limit, span)
        <= 0
        or min(rim, detail, hold, front, transverse, oblique, poles, back) < 0
    ):
        raise ValueError("Invalid projection weights")
    n = normals(v, t)
    base = images[0].camera.R
    pieces = []
    stats = {}
    for i, e in enumerate(images):
        u, w, h = base @ e.camera.R[2]
        importance = ramp(0.72, 0.975, abs(u))
        weight = oblique * (1.0 - importance) + transverse * importance
        if not i:
            weight = front
        elif h < -0.9:
            weight = back
        elif abs(w) > 0.68:
            weight = poles
        weight *= e.gain
        if weight <= 0:
            continue
        samples = 0
        for p, a, b, s in rows(
            v,
            t,
            n,
            e,
            span,
            pitch=pitch,
            stride=stride,
            band=band,
            margin=margin,
            robust=robust,
            incidence=incidence,
            rim=rim,
            detail=detail,
            hold=hold,
            offset=offset,
            primary=1.0 if i else front,
        ):
            pieces.append((p, a, b, s * weight))
            samples += len(p)
        stats[e.name] = samples
    if not pieces:
        return np.zeros_like(v), dict(samples=stats)
    p, a, b, w = [np.concatenate(group) for group in zip(*pieces)]
    change = solve(v, p, a, b, w, sigma=sigma * span, ridge=penalty, limit=limit * span)
    if carrier:
        from depth.shell.field_axis import field_axis
        from project_width import direction
        from depth.shell.fairing import smooth, iterations
        from depth.shell.surface import average

        # A normal is unreliable at a fold. The oriented area of its
        # neighbourhood assigns image authority once for both flanks.
        radius, power, in_plane, attenuation = carrier
        if (
            radius <= 0
            or power < 1
            or not 0 <= in_plane <= 1
            or not 0 <= attenuation <= 1
        ):
            raise ValueError("Invalid ray preference")
        axis = field_axis(v, t, span * radius)
        delta = np.zeros_like(change)
        votes = np.zeros(len(v), "f")
        for i, e in enumerate(images):
            # Weight measured directions continuously. A moving crease
            # cannot cross an abrupt threshold between two camera cells.
            merit = np.maximum(0.0, axis @ e.camera.R[2]) ** power
            strength = np.max(abs(base @ e.camera.R[2])) ** (2.0 * power)
            weight = merit * strength * (front if i == 0 else 1.0)
            u = direction(e.camera, v, 1.0)
            delta += u * (weight * scalar(change, u))[:, None]
            votes += weight
        m = 1.0e-6
        change = (
            in_plane * change
            + (1.0 - in_plane)
            * (delta + m * change)
            / np.maximum(m, votes + m)[:, None]
        )
        if attenuation:
            g = average(t, len(v))
            k = iterations(v, t, radius * 0.32 * span)
            a = smooth(g, np.float32(n), k)
            confidence = 1.0 - ramp(0.038, 0.28, 1.0 - np.linalg.norm(a, axis=1))
            confidence = smooth(g, confidence, k)
            change *= (1.0 - attenuation * (1.0 - confidence))[:, None]
    return change * gain, dict(samples=stats)
