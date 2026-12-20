"""Move a shared material point only in directions measured by its images.

Track changes in measured surface direction in both directions.  A track
adds two constraints in the sensor plane, never an edited target image.
Smooth the equations in object space before solving.  Opposite sides of
a thin object then travel together even if only one has a stable trace.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from base import ramp
from depth.shell.screen import differential
from depth.shell.outline import constraints
from depth.shell.surface import normals
from depth.shell.match import raster_normals
from bundle import correspondence


def camera_votes(
    v, t, n, e, span, *, pitch, spacing, options, depth, range_width, feature, weight
):
    c, mask, _, z, desired, valid, _ = constraints(e, pitch * span)
    actual, seen, d = raster_normals(c, mask.shape[::-1], v, t, n, exterior_only=True)
    size = span * c.scale
    screen = mask & (valid > 0.55)
    step = max(1, int(round(spacing * size)))
    start = step // 2
    y, x = np.array(np.where(seen[start::step, start::step])) * step + start
    q = np.stack([x, y, d[y, x]], axis=1)
    p = c.unproject(q)
    u, w, ray = differential(c, q)
    area = step**2 / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1.0e-7)
    gap, wgt = correspondence(actual, desired, seen, screen, q[:, :2], size, **options)
    # Reject an endpoint falling on a different layer, even with a
    # subpixel round trip. A range observation is weaker than an offset.
    j = np.clip(np.rint(y + gap[:, 1]).astype(int), 0, mask.shape[0] - 1)
    i = np.clip(np.rint(x + gap[:, 0]).astype(int), 0, mask.shape[1] - 1)
    dz = z[j, i] - d[y, x]
    similarity = np.sum(desired[j, i] * actual[y, x], axis=1)
    confidence = ramp(-0.2, 0.92, similarity)
    matches = np.where(screen[j, i], wgt * (0.17 + 0.83 * confidence), 0.0)
    nearby = 1.0 / np.hypot(1.0, dz / (span * range_width))
    # Prefer reliable projected structure to the ambiguous interior of
    # a plane. Retain the zero offsets in stable flat patches as anchors.
    if feature:
        from depth.shell.screen import lowpass

        avg = lowpass(actual, seen, max(0.67, feature * size))[y, x]
        contrast = 1.0 - np.linalg.norm(avg, axis=1)
        matches *= 0.08 + 0.92 * ramp(0.002, 0.06, contrast)
    grad = np.stack(
        [u / c.scale, w / c.scale, np.broadcast_to(c.R[2], p.shape)], axis=1
    )
    values = np.column_stack([gap / c.scale, dz])
    conf = weight * e.gain * area * matches * (0.50 + 0.50 * nearby)
    scale = np.column_stack([conf, conf, conf * depth * nearby])
    return p, grad, values, scale


def solve(v, p, a, b, weight, *, sigma, ridge, limit, samples=2.0):
    """Solve (sum w J'J + regulariser) dx = sum w J'b in each neighbourhood."""
    if sigma <= 0 or limit <= 0 or ridge <= 0 or samples < 1 or np.any(weight < 0):
        raise ValueError("Invalid spatial metric")
    start = v.min(axis=0)
    cell = max(sigma / samples, np.ptp(v, axis=0).max() / 126.0)
    dim = np.ceil(np.ptp(v, axis=0) / cell).astype(int) + 4
    indices = np.clip((p - start) / cell + 1.0, 0.0, dim - 1.0001)
    active = weight.sum(1) > 1.0e-11
    indices, a, b, weight = [x[active] for x in (indices, a, b, weight)]
    ij = np.floor(indices).astype(int)
    fraction = indices - ij
    pos = ((v - start) / cell + 1.0).T
    # Store only the independent coefficients, and filter in physical units.
    lhs = np.zeros((len(v), 3, 3), "f")
    rhs = np.zeros_like(v, dtype="f")
    sob = weight[..., None] * a
    all_values = np.concatenate((a, b[:, :, None]), axis=2)
    dof = [(i, j) for i in range(3) for j in range(i, 4)]
    eq = np.stack(
        [(sob[:, :, i] * all_values[:, :, j]).sum(1) for i, j in dof], axis=1
    ).astype("f")
    grid = np.zeros((*dim, len(dof)), "f")
    for corner in np.ndindex(2, 2, 2):
        f = np.prod(np.where(corner, fraction, 1.0 - fraction), axis=1)
        np.add.at(grid, tuple((ij + corner).T), eq * f[:, None])
    for k, (i, j) in enumerate(dof):
        field = gaussian_filter(grid[..., k], sigma / cell, mode="constant")
        sample = map_coordinates(field, pos, order=1, mode="nearest")
        if j == 3:
            rhs[:, i] = sample
        else:
            lhs[:, i, j] = lhs[:, j, i] = sample
    penal = ridge * (
        cell**3 / sigma / np.sqrt(2 * np.pi) + np.trace(lhs, axis1=1, axis2=2) / 3
    )
    lhs[:, np.arange(3), np.arange(3)] += penal[:, None]
    dx = np.linalg.solve(lhs, rhs[..., None])[:, :, 0]
    return dx / np.hypot(1.0, np.linalg.norm(dx, axis=1)[:, None] / limit)


def move(
    v,
    t,
    images,
    span,
    *,
    pitch=0.012,
    spacing=0.038,
    sigma=0.154,
    limit=0.072,
    ridge=0.055,
    depth=0.03,
    range_width=0.12,
    feature=0.124,
    front=2.0,
    oblique=1.0,
    poles=0.2,
    back=0.68,
    options=None,
    axes=(1.0, 1.0, 1.0),
    gain=1.0,
    primary=None,
):
    n = normals(v, t)
    base = images[0].camera.R
    obs = []
    counts = {}
    for e in images:
        a, r, h = base @ e.camera.R[2]
        diag = 4.0 * a * a * h * h
        weight = (
            1.0
            + abs(h) ** 8 * ((front if h > 0 else back) - 1.0)
            + r**8 * (poles - 1.0)
            + diag * (oblique - 1.0)
        )
        rows = camera_votes(
            v,
            t,
            n,
            e,
            span,
            pitch=pitch,
            spacing=spacing,
            options=options or {},
            depth=depth,
            range_width=range_width,
            feature=feature,
            weight=weight,
        )
        obs.append(rows)
        counts[e.name] = float(np.round(rows[-1][:, 0].sum() / span**2, 4))
    p, j, b, w = [np.concatenate(values) for values in zip(*obs)]
    dx = solve(v, p, j, b, w, sigma=sigma * span, ridge=ridge, limit=limit * span)
    if primary is not None:
        # Only trust the primary view to drive movement across the image
        # on surfaces facing it. Use the carrier, not the instantaneous
        # angle at a wrinkle or sharp fold.
        from depth.shell.field_axis import field_axis

        lo, hi, scale = primary
        if not (-1.0 <= lo < hi <= 1.0 and scale > 0):
            raise ValueError("Invalid primary incidence interval")
        taper = ramp(lo, hi, field_axis(v, t, scale * span) @ base[2])
        dx = dx * taper[:, None]
    return (((dx @ base.T) * axes) @ base) * gain, dict(weights=counts, sites=len(p))
