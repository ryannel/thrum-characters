"""Fit one surface by differentiating what the fixed cameras see.

Changing a vertex height changes its area-weighted normal and moves its
projection across a spatially varying field. Solve those terms together.
A ray at grazing incidence can localise an image edge, but cannot provide
a stable derivative for range. Keep their precision weights separate.
"""

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg

from base import unit, ramp
from raster import interp
from depth.section import raster_camera
from depth.shell.screen import differential, lowpass
from depth.shell.normal_fit import scalar
from depth.shell.surface import average, normals
from depth.shell.field_axis import field_axis
from depth.shell.fairing import smooth, iterations
from depth.shell.normal_jacobian import derivative
from depth.shell.strain_fit import project, principal, motion_axis
from depth.shell.outline import constraints
from surface_flow import distribute


def image_gradient(field, mask, sigma, indices):
    u = lowpass(field, mask, sigma)
    return tuple(
        cv2.Sobel(u, cv2.CV_32F, d, 1 - d, scale=0.125)[indices] for d in (1, 0)
    )


def moments(gradient, delta, weight, range_axis, gap, precision):
    """Sufficient statistics of |D h + g h - delta|² plus range rows.

    D differentiates the interpolated mesh orientation. It only depends
    on the mesh, so its sparse products are formed once for all cameras.
    """
    wx = weight[:, None]
    return np.column_stack(
        (
            weight,
            wx * delta,
            wx * gradient,
            weight * scalar(gradient, gradient) + precision * range_axis**2,
            weight * scalar(gradient, delta) + precision * range_axis * gap,
        )
    )


def assemble(x, t, axis, stats, *, floor):
    _, area, mats = derivative(x, t, axis)
    norm = area / np.maximum(floor, stats[:, 0])
    # Form each D^T W D once, then add its symmetric cross terms.
    K = sparse.diags(norm * stats[:, 7], format="csr")
    rhs = norm * stats[:, 8]
    for j, D in enumerate(mats):
        left = D.T.tocsr()
        K = K + left @ D.multiply((stats[:, 0] * norm)[:, None]).tocsr()
        cross = D.multiply((stats[:, 4 + j] * norm)[:, None]).tocsr()
        K = K + cross + cross.T
        rhs += left @ (norm * stats[:, 1 + j])
    return K, rhs


def boundaries(
    c,
    mask,
    source,
    d,
    z,
    target,
    visible,
    actual,
    hit,
    bar,
    t,
    axis,
    span,
    *,
    rim,
    turn,
    gap,
    horizon,
):
    """Measure normal speed of apparent contours. A point between
    occupied and empty pixels belongs to the foreground triangle.
    """
    from depth.shell.occluding import outline, match_outline
    from turn_fit import measurements
    import layers

    def pairs():
        if rim:
            values = match_outline(
                outline(visible, d, c.scale),
                outline(mask, z, c.scale),
                c,
                span,
                reach=0.142,
                limit=horizon,
            )
            if values is not None:
                yield rim, False, values
        if turn:
            for values in measurements(
                actual,
                target,
                visible,
                source,
                d,
                z,
                c,
                span,
                thickness=0.0,
                minimum=0.071,
                high=0.21,
                limit=horizon,
            ):
                yield turn, False, values
        if gap:
            est = layers.detect(
                d, visible, c, span, scale=0.014, drop=0.086, margin=0.055, sharp=0.47
            )
            obs = layers.detect(
                z, source, c, span, scale=0.014, drop=0.086, margin=0.055, sharp=0.47
            )
            # Locate the *foreground* hit a small distance inside its
            # measured contour, not the background behind a steep drop.
            if len(est.xy) and len(obs.xy):
                for k, values in enumerate(
                    layers.pairs(
                        est,
                        obs,
                        c,
                        span,
                        reach=0.145,
                        angle=0.043,
                        limit=horizon,
                        radius=0.016,
                        thickness=0.016,
                    )
                ):
                    # Only use the votes at the leading surface.
                    if k != 1:
                        continue
                    yield gap, True, values
                    break

    out = np.zeros((len(axis), 2), "f")
    for weight, internal, (points, normal, want, mass) in pairs():
        if len(points) == 0:
            continue
        p = c.project(points)
        # Match the leading surface in a subpixel stencil. Do not mix
        # two different depths at the boundary.
        radius = 1 if not internal else max(1, int(round(c.scale * span * 0.021)))
        near = np.rint(p[:, :2]).astype(int)
        yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
        x = np.clip(near[:, 0, None] + xx.ravel(), 0, hit.shape[1] - 1)
        y = np.clip(near[:, 1, None] + yy.ravel(), 0, hit.shape[0] - 1)
        distance = ((x - p[:, 0, None]) ** 2 + (y - p[:, 1, None]) ** 2) + (
            (d[y, x] - p[:, 2, None]) * c.scale
        ) ** 2
        distance[hit[y, x] < 0] = np.inf
        index = np.arange(len(p)), np.argmin(distance, axis=1)
        sel = y[index], x[index]
        valid = distance[index] < (max(2.0 * radius, 1.9)) ** 2
        tri = t[hit[sel][valid]]
        uv = bar[sel][valid]
        w = np.column_stack((1.0 - uv.sum(1), uv))
        direction = np.einsum("ijk,ij->ik", axis[tri], w)
        jac = scalar(normal[valid], direction)
        # A contour length divided by a physical radius is a
        # dimensionless contribution to the displacement stiffness.
        m = mass[valid] * weight / span
        row = np.column_stack((m * jac**2, m * jac * want[valid]))
        distribute(out, tri, uv, row)
    return out


def image(
    x,
    t,
    n,
    carrier,
    axis,
    span,
    exposure,
    *,
    pitch,
    band,
    margin,
    angle,
    depth,
    range_slack,
    incidence,
    projected,
    source,
    facing,
    power,
    detail,
    lines,
    stability=None,
):
    c, m, sdf, z, target, reliable, _ = constraints(exposure, pitch * span)
    hit, bar, d = raster_camera(
        c, np.float32(c.project(x)), t, *m.shape[::-1], exterior_only=True
    )
    visible = hit >= 0
    source_mask = m & (reliable > 0.56)
    common = source_mask & visible
    size = c.scale * span
    actual = np.zeros_like(target, dtype="f")
    if visible.any():
        actual[visible] = unit(interp(n, t, hit[visible], bar[visible])) @ np.float32(
            c.R.T
        )
    use = np.where(common)
    count = len(use[0])
    out = np.zeros((len(x), 9), "f")
    if not count:
        return out, 0, np.zeros((len(x), 2), "f")
    sigma = max(0.69, size * band)
    if stability is not None:
        from motion_curvature import coherent
        quality = coherent(target, source_mask, sigma, angle * .25)[use]
    uv = np.stack((use[1], use[0], d[use]), axis=1)
    gu, gv, ray = differential(c, uv)
    # Discontinuities receive an image equation, never a connection
    # between vertices on opposite sides of the discontinuity.
    a, b = image_gradient(actual, visible, sigma, use)
    if source:
        aa, bb = image_gradient(target, source_mask, sigma, use)
        a += source * (aa - a)
        b += source * (bb - b)
        del aa, bb
    nx = actual[use]
    ny = target[use]
    residual = ny - nx
    if detail != 1.0:
        residual -= (1.0 - detail) * lowpass(target - actual, common, sigma * 2.0)[use]
    delta = residual @ np.float32(c.R)
    cosine = scalar(nx, ny)
    attenuation = ramp(-0.63, 0.32, cosine) / np.hypot(
        1.0, np.linalg.norm(residual, axis=1) / angle
    )
    confidence = (
        ramp(0.0, margin, sdf[use] / size) * ramp(-0.15, 0.42, ny[:, 2]) * exposure.gain
    )
    gap = z[use] - d[use]
    slack = span * range_slack
    perspective = d[use] * 0.0 + 1.0
    if getattr(c, "inverse_distance", 0.0):
        perspective = 1.0 - c.inverse_distance * (d[use] - c.offset[2])
    sample_area = (perspective / c.scale) ** 2
    sides = scalar(nx @ np.float32(c.R), ray)
    precision = depth * ramp(0.13, incidence, sides) * ramp(0.0, incidence, ny[:, 2])
    precision *= ramp(-0.31, 0.91, cosine) / np.hypot(1.0, gap / slack)
    triangles = t[hit[use]]
    uvw = bar[use]
    # The tangent displacement of the material point and the range
    # derivative at a stationary pixel are different linear functionals.
    for start in range(0, count, 95000):
        sl = slice(start, start + 95000)
        tri = triangles[sl]
        pair = uvw[sl]
        w = np.column_stack((1.0 - pair.sum(1), pair))
        move = np.einsum("ijk,ij->ik", axis[tri], w)
        axis_normal = nx[sl] @ np.float32(c.R)
        merit = np.einsum("ijk,ij->ik", carrier[tri], w)
        merit = scalar(merit, unit(ray[sl]))
        factor = np.clip((1.0 - facing) * merit + facing * sides[sl], 0.0, 1.0) ** power
        wt = sample_area[sl] * confidence[sl] * factor
        dz = scalar(axis_normal, move) / np.maximum(0.27, sides[sl])
        du, dv = scalar(move, gu[sl]), scalar(move, gv[sl])
        g = -(du[:, None] * a[sl] + dv[:, None] * b[sl]) @ np.float32(c.R)
        diff = delta[sl]
        diff = diff - axis_normal * scalar(diff, axis_normal)[:, None]
        g = g - axis_normal * scalar(g, axis_normal)[:, None]
        data = moments(
            projected * g,
            diff,
            wt * attenuation[sl],
            dz,
            slack * np.tanh(gap[sl] / slack),
            wt * precision[sl] / slack**2,
        )
        distribute(out, tri, pair, data)
        if stability is not None:
            distribute(stability, tri, pair, np.column_stack((wt, wt*quality[sl])))
    curves = (
        boundaries(
            c,
            m,
            source_mask,
            d,
            z,
            target,
            visible,
            actual,
            hit,
            bar,
            t,
            axis,
            span,
            **lines,
        )
        if lines
        else np.zeros((len(x), 2), "f")
    )
    return out, count, curves


def refine(
    v,
    t,
    images,
    span,
    *,
    pitch=0.0058,
    band=0.019,
    margin=0.064,
    angle=0.32,
    depth=0.082,
    range_slack=0.094,
    incidence=0.62,
    projected=0.84,
    source=0.26,
    facing=0.36,
    power=2.0,
    detail=0.82,
    rim=0.0,
    turn=0.0,
    gap=0.0,
    horizon=0.051,
    edge_floor=0.33,
    window=0.218,
    authority=2.8,
    cardinal=7.0,
    reserve=0.11,
    axis_power=5.0,
    rays=0.56,
    reach=0.08,
    stretch=0.041,
    floor=0.12,
    limit=0.024,
    gain=1.0,
    sweeps=110,
    visibility=None,
    curvature=0.,
):
    if (
        min(
            span,
            pitch,
            band,
            margin,
            angle,
            range_slack,
            incidence,
            power,
            window,
            authority,
            axis_power,
            reach,
            stretch,
            floor,
            limit,
            sweeps,
        )
        <= 0
        or min(depth, gain, curvature) < 0
    ):
        raise ValueError("Invalid physical scale or precision")
    if any(not 0.0 <= p <= 1.0 for p in (source, facing, rays, detail, reserve)):
        raise ValueError("Invalid interpolation")
    x = np.float32(v)
    n = normals(x, t)
    views = principal(images, cardinal, reserve)
    broad = field_axis(x, t, window * span)
    guide = unit(smooth(average(t, len(v)), n, iterations(x, t, 0.035 * span)))
    radial = motion_axis(x, views, broad, authority=authority, power=axis_power)
    mix = rays * ramp(0.14, 0.66, scalar(guide, radial))
    axis = unit(guide + mix[:, None] * (radial - guide))
    stats = np.zeros((len(x), 9), "f")
    counters = {}
    stability = np.zeros((len(x),2),"f") if curvature else None
    borders = np.zeros((len(x), 2), "f")
    lines = (
        dict(rim=rim, turn=turn, gap=gap, horizon=horizon) if rim or turn or gap else {}
    )
    for i, e in enumerate(views):
        r, count, curves = image(
            x,
            t,
            n,
            broad,
            axis,
            span,
            e,
            pitch=pitch,
            band=band,
            margin=margin,
            angle=angle,
            depth=depth,
            range_slack=range_slack,
            incidence=incidence,
            projected=projected,
            source=source,
            facing=facing,
            power=power,
            detail=detail,
            lines=lines,
            stability=stability,
        )
        weight = images[i].gain * (
            edge_floor + (1.0 - edge_floor) * e.gain / max(images[i].gain, 1.0e-6)
        )
        borders += curves * weight * (authority if i == 0 else 1.0)
        stats += r * (authority if i == 0 else 1.0)
        counters[e.name] = count
    length = span * reach
    # Screen displacement where no ray arrives and regularise edge strain.
    prior, _, mass = project(x, t, axis, n, n, np.zeros(len(v), "f"), length, stretch)
    live = mass * (length**2)
    K, b = assemble(x, t, axis, stats, floor=np.maximum(live * floor, 1.0e-16))
    system = K + prior + sparse.diags(borders[:, 0], format="csr")
    b += borders[:, 1]
    if stability is not None:
        from motion_curvature import curvature as bending
        confidence = stability[:,1]/np.maximum(stability[:,0],1.e-12)
        system = system + bending(x,t,axis,confidence,span*curvature)
    if visibility is not None:
        from preserve_hits import constrained

        delta, summary = constrained(
            v,
            t,
            images,
            axis,
            system,
            b,
            sweeps=sweeps,
            cap=span * limit,
            gain=gain,
            **visibility,
        )
        return delta, dict(pixels=counters, **summary)
    pre = sparse.diags(1.0 / np.maximum(system.diagonal(), 1.0e-10), format="csr")
    sol, code = cg(system, b, M=pre, rtol=0.0008, maxiter=sweeps)
    if code < 0 or not np.isfinite(sol).all():
        raise ValueError("Invalid fit")
    residual = float(np.linalg.norm(system @ sol - b) / max(1.0e-11, np.linalg.norm(b)))
    cap = span * limit
    shift = gain * cap * np.tanh(sol / cap)
    return axis * shift[:, None], dict(
        pixels=counters, residual=residual, maximum=float(abs(sol).max())
    )
