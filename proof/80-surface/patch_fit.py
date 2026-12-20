"""Linearize the same first-hit ranges, normals and contour shifts jointly.

Unknowns are 3D patch velocities. Images, their masks and all cameras are
fixed, including when a coordinate would otherwise slide across a fold.
Position and tilt share the same six variables. There is no independent
degree of freedom to change a stored shading normal.
"""

import cv2
import numpy as np
from base import unit, ramp
from raster import interp
from depth.section import raster_camera
from depth.shell.outline import constraints
from depth.shell.screen import differential, lowpass
from depth.shell.surface import normals
from depth.shell.normal_fit import scalar
from surface_motion import System, partition, skew, motion_jacobian, interpolate
from rim_transport import curves, hits, link
from surface_motion import attach
from edge_limits import view as edge_view


def terms(n, q, grad):
    """Jacobian of a material normal relative to an Eulerian sensor field.

    n is the current world normal, q is relative to the patch center in
    patch units. grad gives the change in the observed normal for a 3D
    translation by one patch unit, including perspective magnification.
    """
    return np.concatenate((-grad, grad @ skew(q) - skew(n)), axis=2)


def weight(error, scale):
    return 1.0 / np.hypot(1.0, error / scale)


def limits(
    eq,
    v,
    t,
    e,
    span,
    c,
    mask,
    z,
    valid,
    hit,
    uv,
    d,
    *,
    strength,
    width,
    minimum,
    margin,
    band,
    options,
):
    """Oriented contour against background or another, farther surface."""
    part = eq.part
    a, outer = curves(d, hit >= 0, c, span, minimum=minimum, band=band)
    if e.ordering is not None:
        raw = e.ordering
        value, score = [
            cv2.resize(
                np.float32(field), mask.shape[::-1], interpolation=cv2.INTER_AREA
            )
            for field in (np.where(raw.valid, raw.raw, 0.0), raw.valid)
        ]
        z = np.where(score > 0.25, value / np.maximum(score, 0.001), np.nan)
    else:
        z = np.where(valid > 0.25, z, np.nan)
    b, rim = curves(z, mask, c, span, minimum=minimum, band=band)
    result = link(a, b, outer, rim, c, span, **options)
    if result is None:
        return {}
    i, axis, gap, w, error = result
    y, x = hits(a, i, hit, d)
    q = np.column_stack((x, y, d[y, x]))
    label, delta = attach(part, c, q, t[hit[y, x]], uv[y, x])
    jac = motion_jacobian(delta, axis)
    length = w / part.size
    area = margin * span / part.size * length
    target = gap / part.size
    scale = width * span / part.size
    eq.add(
        label,
        jac,
        target,
        strength * area * weight(error, width * span) / (scale * scale),
    )
    return dict(
        pairs=len(label),
        outer=int(np.sum(outer[i])),
        length=float(w.sum()),
        residual=float(np.average(abs(error), weights=w)),
    )


def ordered_overlap(source, render, mask, minimum, radius):
    """Distinguish a displaced step from a change of absolute range.

    Suppress a depth equation only where both surfaces actually change
    layer nearby and swapping layers explains the discrepancy better.
    A smooth gradient or a change to the height of one plane is retained.
    Contours supply a constraint even where depth equations disagree.
    """
    if radius < 1 or minimum <= 0:
        raise ValueError("Invalid contour support")
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), "B")

    def maximum(g):
        return cv2.dilate(np.float32(g), kernel)

    def jump(d):
        out = np.zeros_like(d, "f")
        for axis in (0, 1):
            a, b = (
                (np.s_[:, :-1], np.s_[:, 1:])
                if axis == 1
                else (np.s_[:-1, :], np.s_[1:, :])
            )
            change = np.where(mask[a] & mask[b], np.abs(d[a] - d[b]), 0.0)
            out[a] = np.maximum(out[a], change)
            out[b] = np.maximum(out[b], change)
        return maximum(out)

    s = np.where(mask, source, 0.0)
    r = np.where(mask, render, 0.0)
    gap = s - r
    nearby = np.minimum(jump(s), jump(r)) >= minimum

    def available(a, delta):
        low = -maximum(np.where(mask, -a, -1.0e30))
        high = maximum(np.where(mask, a, -1.0e30))
        return np.where(delta > 0, high - a, a - low)

    exchange = np.minimum(available(s, -gap), available(r, gap))
    other = nearby & (np.abs(gap) > minimum) & (exchange > 0.5 * np.abs(gap))
    return mask & ~other


def pixel_terms(
    eq,
    v,
    t,
    n,
    e,
    span,
    *,
    pitch,
    stride,
    normal,
    depth,
    outlines,
    width,
    depth_scale,
    angle_scale,
    margin,
    minimum,
    band,
    blur,
    limit,
    outer_options,
    sections,
    section_options,
):
    c, m, sdf, z, target, valid, ratio = constraints(e, pitch * span)
    h, w = m.shape
    face, uv, d = raster_camera(
        c, np.float32(c.project(v)), t, w, h, exterior_only=True
    )
    stats = {}
    if sections:
        # Apparent length times band width gives area in patch units.
        # These are the same units as the interior samples below.
        settings = dict(
            reach=outer_options.get("reach", 0.142),
            layer=0.32,
            inner=1.0,
            rim=1.0,
            minimum=minimum,
            band=band,
        )
        settings.update(section_options)
        stats["sections"] = edge_view(
            eq,
            v,
            t,
            e,
            span,
            None,
            pitch=pitch,
            width=width,
            strength=sections * margin * eq.part.size / (span * width**2),
            frame=(c, m, z, valid, face, uv, d),
            **settings,
        )
    if outlines:
        stats["contours"] = limits(
            eq,
            v,
            t,
            e,
            span,
            c,
            m,
            z,
            valid,
            face,
            uv,
            d,
            strength=outlines,
            width=width,
            minimum=minimum,
            margin=margin,
            band=band,
            options=outer_options,
        )
    part = eq.part
    common = m & (valid > 0.55) & (face >= 0) & np.isfinite(z)
    common = ordered_overlap(
        z,
        d,
        common,
        max(minimum * span, 3.0 / c.scale),
        1 + int(np.ceil(outer_options.get("reach", 0.11) * span * c.scale)),
    )
    step = max(1, int(round(stride * span * c.scale)))
    yy, xx = (
        np.array(np.where(common[step // 2 :: step, step // 2 :: step])) * step
        + step // 2
    )
    if not len(xx):
        return stats
    if normal:
        measured = common & (np.linalg.norm(target, axis=2) > 0.5)
        field = np.zeros((*face.shape, 3), "f")
        field[common] = unit(interp(n, t, face[common], uv[common]))
        ref = target @ np.float32(c.R)
        if blur > 0:
            s = max(0.6, blur * span * c.scale)
            ref = unit(lowpass(ref, measured, s))
            field = unit(lowpass(field, measured, s))
        average = 0.5 * (field + ref)
        gx = cv2.Sobel(average, cv2.CV_32F, 1, 0, scale=0.125)
        gy = cv2.Sobel(average, cv2.CV_32F, 0, 1, scale=0.125)
    for begin in range(0, len(xx), 50000):
        x, y = xx[begin : begin + 50000], yy[begin : begin + 50000]
        q = np.column_stack((x, y, d[y, x]))
        tri = face[y, x]
        bary = uv[y, x]
        label, delta = attach(part, c, q, t[tri], bary)
        du, dv, ray = differential(c, q)
        current = unit(interp(n, t, tri, bary))
        mass = (step / (c.scale * part.size)) ** 2
        incidence = scalar(current, unit(ray))
        base = mass * valid[y, x] * ramp(0.015, 0.42, incidence)
        # Keep silhouette and interior pressures separate. Where a sensor
        # straddles two layers the contour equations supply the displacement.
        base *= ramp(0.0, max(1.5, 0.015 * span * c.scale), sdf[y, x])
        dz = (z[y, x] - d[y, x]) / span
        if depth:
            aligned = scalar(current, ray)
            scale = depth_scale * span / part.size
            residual = aligned * dz * span / part.size
            row = motion_jacobian(delta, current)
            strength = depth * base * weight(dz, depth_scale) / (scale * scale)
            desired = np.clip(
                residual, -limit * span / part.size, limit * span / part.size
            )
            eq.add(label, row, desired, strength)
        if normal:
            a = field[y, x]
            b = ref[y, x]
            j = part.size * (
                gx[y, x, :, None] * du[:, None, :] + gy[y, x, :, None] * dv[:, None, :]
            )
            jac = terms(a, delta, j)
            target_shift = b - a
            magnitude = np.linalg.norm(target_shift, axis=1)
            trust = weight(magnitude, angle_scale) * weight(
                dz, max(depth_scale * 3.0, 0.12)
            )
            strength = normal * base * measured[y, x] * trust / (angle_scale**2)
            for k in range(3):
                eq.add(label, jac[:, k], target_shift[:, k], strength)
    stats["sampled"] = len(xx)
    return stats


def recover(
    v,
    t,
    images,
    span,
    *,
    cell=0.11,
    blend=0.57,
    pitch=0.009,
    stride=0.018,
    normal=1.0,
    depth=0.45,
    outlines=1.0,
    width=0.034,
    depth_scale=0.064,
    angle_scale=0.18,
    margin=0.08,
    minimum=0.077,
    band=0.024,
    blur=0.019,
    limit=0.1,
    front=2.0,
    poles=0.44,
    stiffness=26.0,
    bending=0.48,
    damping=0.8,
    max_step=0.07,
    steps=80,
    outer_options=None,
    sections=0.0,
    section_options=None,
):
    if (
        min(cell, pitch, stride, width, depth_scale, angle_scale, max_step, span, limit)
        <= 0
    ):
        raise ValueError("Invalid spatial or confidence scale")
    if min(normal, depth, outlines, sections, front, poles, margin, blur) < 0:
        raise ValueError("Negative influence")
    part = partition(v, t, cell * span)
    eq = System(part)
    n = normals(np.float32(v), t)
    stats = {}
    for i, e in enumerate(images):
        gain = e.gain * (
            front
            if i == 0
            else 1.0 - (1.0 - poles) * (e.camera.R[2] @ images[0].camera.R[1]) ** 2
        )
        stats[e.name] = pixel_terms(
            eq,
            v,
            t,
            n,
            e,
            span,
            pitch=pitch,
            stride=stride,
            normal=normal * gain,
            depth=depth * gain,
            outlines=outlines * gain,
            width=width,
            depth_scale=depth_scale,
            angle_scale=angle_scale,
            margin=margin,
            minimum=minimum,
            band=band,
            blur=blur,
            limit=limit,
            outer_options=outer_options or {},
            sections=sections * gain,
            section_options=section_options or {},
        )
    answer, solver = eq.solve(
        stiffness=stiffness, bending=bending, damping=damping, steps=steps
    )
    dx = interpolate(v, t, part, answer, blend)
    length = np.linalg.norm(dx, axis=1) / (max_step * span)
    dx *= np.minimum(1.0, 1.0 / np.maximum(1.0e-6, length))[:, None]
    return dx, dict(
        graph=len(answer),
        samples=eq.samples,
        initial=eq.residual,
        views=stats,
        solver=solver,
    )
