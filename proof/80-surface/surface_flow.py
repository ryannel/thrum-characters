"""Motion on one triangulated surface from registered image constraints.

Each measurement goes to its *visible triangle* first. Velocity estimates
propagate along the mesh, so two sides of an overhang do not exchange
correspondences across air. Use a structure tensor to distinguish measured
motion across a line from unobservable motion parallel to it. The input
cameras, images and validation rays are immutable.
"""

import numpy as np
from scipy.special import ive

from base import unit, ramp
from raster import interp
from depth.section import raster_camera
from depth.shell.surface import graph, normals
from depth.shell.normal_fit import scalar
from depth.shell.outline import constraints
from depth.shell.occluding import outline, match_outline
from depth.shell.screen import differential, lowpass, structure
from bundle import correspondence
from ray_balance import range_rows


def walk(v, t):
    """Undirected graph even at an open attachment, in world units."""
    g = graph(t, len(v))
    g = g.maximum(g.T)
    degree = np.diff(g.indptr)
    if np.any(degree == 0):
        raise ValueError("Isolated point")
    # Long edges of an irregular triangulation must not shortcut the
    # walk. Scale transition rates by inverse squared length, with a
    # finite ceiling for nearly coincident vertices.
    ids = np.repeat(np.arange(len(v), dtype="i"), degree)
    length2 = np.sum((v[ids] - v[g.indices]) ** 2, axis=1)
    step2 = float(np.median(length2))
    if step2 <= 0.0:
        raise ValueError("Degenerate surface")
    ratio = length2 / step2
    g.data[:] = np.exp(-0.5 * np.maximum(0.0, ratio - 1.0)) / degree[ids]
    mean = float(np.dot(length2.astype("f"), g.data) / len(v))
    g.setdiag(np.maximum(0.0, 1.0 - g.sum(1).A1))
    return g, mean


def heat(walk, values, radius):
    """Approximate exp(t(P-I)) by Bessel-weighted Chebyshev polynomials.

    Each random walk step contributes half its mean squared length to
    variance in either tangent direction. A constant is invariant. Truncate
    by tail weight, independent of resolution and the length unit.
    """
    g, step2 = walk
    if radius < 0 or step2 <= 0:
        raise ValueError("Invalid diffusion scale")
    if radius == 0:
        return values.copy()
    scale = 2.0 * radius**2 / step2
    count = int(np.ceil(6.0 * (1 + np.sqrt(scale))))
    factors = 2.0 * ive(np.arange(count), scale)
    factors[0] *= 0.5
    factors /= factors.sum()
    a = values
    b = g @ a
    out = a * float(factors[0]) + b * float(factors[1])
    for c in factors[2:]:
        a, b = b, 2.0 * (g @ b) - a
        out += float(c) * b
    return out


def moments(axis, target, mass):
    """Compress an arbitrary number of 1-D equations to nine moments."""
    if np.any(mass < 0) or not np.isfinite(mass).all():
        raise ValueError("Invalid precision")
    weighted = axis * mass[..., None]
    return np.concatenate(
        (
            np.sum(weighted * axis, axis=1),
            np.sum(weighted * axis[:, :, [1, 2, 0]], axis=1),
            np.sum(weighted * target[..., None], axis=1),
        ),
        axis=1,
    )


def velocity(m, ridge, limit):
    if min(ridge, limit) <= 0:
        raise ValueError("Invalid step")
    H = np.zeros((len(m), 3, 3), dtype="f")
    j = np.arange(3)
    H[:, j, j] = m[:, :3]
    H[:, j, (j + 1) % 3] = H[:, (j + 1) % 3, j] = m[:, 3:6]
    H[:, j, j] += ridge * np.maximum(0.03, m[:, :3].sum(1, keepdims=True) / 3.0)
    # No motion in the absence of data, including the diffusion tail.
    pick = np.flatnonzero(m[:, :3].sum(1) > 1.0e-6)
    d = np.zeros((len(m), 3), dtype="f")
    d[pick] = np.linalg.solve(H[pick], m[pick, 6:, None])[:, :, 0]
    return d / np.hypot(1.0, np.linalg.norm(d, axis=1, keepdims=True) / limit)


def distribute(out, triangles, barycentric, m):
    a, b = barycentric.T
    for j, w in enumerate((1.0 - a - b, a, b)):
        np.add.at(out, triangles[:, j], np.float32(m * w[:, None]))


def observe(
    v,
    t,
    n,
    image,
    span,
    *,
    pitch,
    spacing,
    blur,
    robust,
    margin,
    options,
    flow,
    along,
    across,
    depth,
    contrast,
    rim,
    edge,
    hold,
):
    c, mask, sdf, z, target, reliable, _ = constraints(image, span * pitch)
    hit, bc, d = raster_camera(
        c, np.float32(c.project(v)), t, *mask.shape[::-1], exterior_only=True
    )
    visible = hit >= 0
    source = mask & (reliable > 0.55)
    seen = np.zeros_like(target, dtype="f")
    seen[visible] = unit(interp(n, t, hit[visible], bc[visible])) @ np.float32(c.R.T)
    size = span * c.scale
    delta = max(1, int(round(spacing * size)))
    offset = delta // 2
    ij = tuple(
        offset + u * delta for u in np.where(visible[offset::delta, offset::delta])
    )
    y, x = ij
    result = np.zeros((len(v), 9), "f")
    if len(x):
        q = np.stack((x, y, d[ij]), axis=1)
        u, w, ray = differential(c, q)
        area = delta**2 / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1.0e-7)
        u /= c.scale
        w /= c.scale
        sigma = max(0.68, blur * size)
        overlap = source & visible
        ax, ay, shift, trust = structure(seen, target, overlap, sigma, ij)
        a = u * ax[:, None] + w * ay[:, None]
        b = -u * ay[:, None] + w * ax[:, None]
        support = ramp(0.0, margin, sdf[ij] / size) * source[ij]
        mean = lowpass(seen, visible, sigma)[ij]
        plane = unit(mean) @ c.R
        diff = z[ij] - d[ij]
        avg = (
            lowpass(
                np.stack((z - d, z - d), axis=2), overlap, max(0.7, size * contrast)
            )[ij][:, 0]
            if contrast
            else 0.0
        )
        derivative, dz, confidence = range_rows(
            plane, ray, diff - avg, span, robust=robust, incidence=0.6
        )
        length = robust * span
        gradient = length * np.tanh(shift / (length * c.scale))
        confidence *= ramp(-0.02, 0.92, scalar(seen[ij], target[ij]))
        confidence *= ramp(0.0, 0.48, target[ij][:, 2])
        direction = trust * support
        if flow:
            gap, cred = correspondence(
                seen, target, visible, source, q[:, :2], size, **options
            )
            gap /= c.scale
            gu = gap[:, 0] * ax + gap[:, 1] * ay
            gv = gap[:, 1] * ax - gap[:, 0] * ay
            weight = cred * flow
        else:
            gu = gv = weight = np.zeros(len(x), "f")
        axes = np.stack((a, b, a, derivative), axis=1)
        values = np.stack((gu, gv, gradient, dz), axis=1)
        weights = np.stack(
            (weight, weight * along, direction * across, confidence * depth * support),
            axis=1,
        )
        # A weak zero-displacement prior in the image tangent. Putting
        # it into the denominator rather than the offset preserves units.
        extra = np.stack(
            (hold + edge * direction, np.full_like(direction, hold * 0.5)), axis=1
        )
        prior = moments(axes[:, :2], values[:, :2] * 0.0, area[:, None] * extra)
        m = moments(axes, values, area[:, None] * weights) + prior
        distribute(result, t[hit[ij]], bc[ij], m)
    if rim and image.silhouette and visible.any():
        pair = match_outline(
            outline(visible, d, c.scale),
            outline(mask, z, c.scale),
            c,
            span,
            reach=2.0 * robust,
            limit=robust,
        )
        if pair is not None:
            p, axis, error, mass = pair
            q = c.project(p)
            xx = np.clip(
                np.column_stack(
                    [np.floor(q[:, 0] + 0.01), np.ceil(q[:, 0] - 0.01)]
                ).astype(int),
                0,
                mask.shape[1] - 1,
            )
            yy = np.clip(
                np.column_stack(
                    [np.floor(q[:, 1] + 0.01), np.ceil(q[:, 1] - 0.01)]
                ).astype(int),
                0,
                mask.shape[0] - 1,
            )
            # Subpixel outlines straddle two pixels. Select the actual
            # first hit and use its barycentrics, including thin layers.
            ids = np.arange(len(p)), np.argmin(abs(d[yy, xx] - q[:, 2, None]), axis=1)
            sel = yy[ids], xx[ids]
            valid = hit[sel] >= 0
            m = moments(axis[:, None], error[:, None], mass[:, None] * rim * span)
            distribute(result, t[hit[sel][valid]], bc[sel][valid], m[valid])
    return result


def refine(
    v,
    t,
    images,
    span,
    *,
    pitch=0.009,
    spacing=0.022,
    blur=0.027,
    robust=0.099,
    margin=0.05,
    options=None,
    flow=1.0,
    along=0.51,
    across=0.52,
    depth=0.038,
    contrast=0.19,
    rim=0.051,
    edge=0.042,
    hold=0.017,
    front=2.65,
    oblique=0.42,
    poles=0.08,
    back=0.68,
    sigma=0.133,
    ridge=0.104,
    limit=0.058,
    gain=0.74,
    ease=0.032,
    carrier=None,
):
    if min(pitch, spacing, blur, robust, margin, span, sigma, ridge, limit) <= 0:
        raise ValueError("Invalid spatial scale")
    if (
        min(
            flow,
            along,
            across,
            depth,
            contrast,
            rim,
            edge,
            hold,
            front,
            oblique,
            poles,
            back,
            ease,
            gain,
        )
        < 0
    ):
        raise ValueError("Invalid measurement weight")
    n = normals(v, t)
    base = images[0].camera.R
    graph_data = walk(v, t)
    acc = np.zeros((len(v), 9), "f")
    masses = {}
    for i, e in enumerate(images):
        u, w, h = base @ e.camera.R[2]
        side = ramp(0.72, 0.975, abs(u))
        weight = (1.0 - side) * oblique + side
        if not i:
            weight = front
        elif h < -0.9:
            weight = back
        elif abs(w) > 0.68:
            weight = poles
        weight *= e.gain
        if weight <= 0:
            continue
        row = observe(
            v,
            t,
            n,
            e,
            span,
            pitch=pitch,
            spacing=spacing,
            blur=blur,
            robust=robust,
            margin=margin,
            options=options or {},
            flow=flow,
            along=along,
            across=across,
            depth=depth,
            contrast=contrast,
            rim=rim,
            edge=edge,
            hold=hold,
        )
        masses[e.name] = float(np.sum(row[:, :3]) * weight / span**2)
        acc += row * weight
    data = heat(graph_data, acc / graph_data[1], sigma * span)
    action = velocity(data, ridge, limit * span)
    if carrier:
        from depth.shell.field_axis import field_axis
        from project_width import direction

        lo, hi, radius, tangent, radial = carrier
        broad = field_axis(v, t, radius * span)
        left = abs(broad @ base[0])
        field = ramp(lo, hi, left)
        ray = direction(images[0].camera, v, 1.0)
        axial = ray * scalar(ray, action)[:, None]
        action = (action - axial) * (
            tangent + (1.0 - tangent) * field[:, None]
        ) + axial * (radial + (1.0 - radial) * field[:, None])
    return gain * heat(graph_data, action, ease * span), dict(weights=masses)
