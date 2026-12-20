"""Motion on connected skin from signed changes of visibility.

Each measurement is attached to the near triangle that actually produced its
sample. A gap between those triangles has no neighbourhood relation, even
if the distance through air is much shorter than the smoothing footprint.
The camera sees movement normal to a projected curve, leaving the other
two degrees of freedom to views that can actually measure them.
"""

import cv2
import numpy as np
from scipy.spatial import cKDTree
from base import unit, ramp
from depth.section import raster_camera
from depth.shell.occluding import outline, edges, Contour
from depth.shell.outline import constraints
from depth.shell.normal_fit import scalar
from depth.shell.fairing import smooth, iterations
from depth.shell.surface import average
from depth.shell.screen import differential


def curves(z, m, c, span, *, minimum=0.074, band=0.021):
    """Keep the original pixel pairs so the foreground hit can be recovered."""
    rim = outline(m, z, c.scale, radius=max(1.0, band * span * c.scale))
    jump = edges(z, m & np.isfinite(z), c.scale, max(minimum * span, 3.0 / c.scale))
    a = Contour(*(np.concatenate(x) for x in zip(rim, jump)))
    keep = np.isfinite(a.near) & (a.area > 0.0)
    return Contour(*(v[keep] for v in a)), np.arange(len(keep))[keep] < len(rim.xy)


def hits(a, ids, hit, z):
    """Return foreground pixel coordinates. Do not query across air in 3D."""
    q = a.xy[ids]
    x, y = np.floor(q).astype(int).T
    i, j = np.ceil(q).astype(int).T
    first = (hit[y, x] >= 0) & ((hit[j, i] < 0) | (z[y, x] >= z[j, i]))
    yy, xx = np.where(first, y, j), np.where(first, x, i)
    if np.any(hit[yy, xx] < 0) or not np.allclose(z[yy, xx], a.near[ids]):
        raise ValueError("No matching first hit")
    return yy, xx


def link(
    a,
    b,
    outer,
    observed_outer,
    c,
    span,
    *,
    reach=0.11,
    direction=0.052,
    depth=0.34,
    limit=0.08,
    occlusion=1.0,
    silhouette=1.0,
    reciprocal=0.095,
):
    """Match both ways at each change of visibility, with a robust range veto."""
    size = span * c.scale
    if not len(a.xy) or not len(b.xy):
        return None

    def desc(edge):
        return np.column_stack(
            [
                edge.xy / (size * reach),
                edge.direction * (direction / reach),
                edge.near / (depth * span),
            ]
        )

    u, r = desc(a), desc(b)
    f = cKDTree(r).query(u)[1]
    bwd = cKDTree(u).query(r)[1]
    src = np.r_[np.arange(len(f)), bwd]
    dst = np.r_[f, np.arange(len(bwd))]
    gap = b.xy[dst] - a.xy[src]
    roll = scalar(a.direction[src], b.direction[dst])
    delta = (a.near[src] - b.near[dst]) / (depth * span)
    normal = unit(a.direction[src] + b.direction[dst])
    cycle = np.vstack([a.xy - a.xy[bwd[f]], b.xy - b.xy[f[bwd]]])
    ok = ramp(0.22, 0.86, roll) * np.exp(-0.5 * scalar(gap, gap) / (size * reach) ** 2)
    ok /= 1.0 + delta**4
    if reciprocal:
        ok /= np.sqrt(1.0 + scalar(cycle, cycle) / (size * reciprocal) ** 2)
    weights = 0.5 * np.r_[a.area, b.area] * ok
    # Foreground observed against sky or against a second, deeper surface.
    # A reliable internal step can become an external edge in a nearby view.
    weights *= np.where(observed_outer[dst], silhouette, occlusion)
    weights *= np.where(outer[src] != observed_outer[dst], 0.6, 1.0)
    use = weights * c.scale > 1.0e-4
    if not use.any():
        return None
    i = src[use]
    q = np.column_stack([a.xy[i], a.near[i]])
    vx, vy, _ = differential(c, q)
    axis = normal[use, :1] * vx + normal[use, 1:] * vy
    metric = np.maximum(np.linalg.norm(axis, axis=1), 1.0e-8)
    axis /= metric[:, None]
    error = scalar(gap[use], normal[use]) / metric
    target = span * limit * np.tanh(error / (span * limit))
    return i, axis, target, weights[use], error


def bearings(e, v, t, span, *, pitch, minimum, band, **options):
    c, m, sdf, z, n, valid, ratio = constraints(e, pitch * span)
    h, w = m.shape
    f, b, d = raster_camera(c, np.float32(c.project(v)), t, w, h, exterior_only=True)
    a, outer = curves(d, f >= 0, c, span, minimum=minimum, band=band)
    if e.ordering is not None:
        key = e.ordering
        value, score = [
            cv2.resize(np.float32(field), (w, h), interpolation=cv2.INTER_AREA)
            for field in (np.where(key.valid, key.raw, 0.0), key.valid)
        ]
        z = np.where(score > 0.25, value / np.maximum(score, 0.001), np.nan)
    else:
        z = np.where(valid > 0.25, z, np.nan)
    target, rim = curves(z, m, c, span, minimum=minimum, band=band)
    matched = link(a, target, outer, rim, c, span, **options)
    if matched is None:
        return
    i, axis, gap, weight, err = matched
    y, x = hits(a, i, f, d)
    coeff = b[y, x]
    bary = np.column_stack([1.0 - coeff.sum(1), coeff])
    tri = t[f[y, x]]
    return tri, bary, axis, gap, weight, err, outer[i]


def records(axis, offset, weight):
    a = axis.astype("f")
    first = a * weight[:, None]
    i, j = np.triu_indices(3)
    return np.float32(np.column_stack([first[:, i] * a[:, j], first * offset[:, None]]))


def system(mass, prior):
    i, j = np.triu_indices(3)
    h = np.empty((len(mass), 3, 3), float)
    h[:, i, j] = h[:, j, i] = mass[:, :6]
    h[:, range(3), range(3)] += prior
    return np.linalg.solve(h, mass[:, 6:, None])[:, :, 0]


def diffuse(v, t, mass, radius, *, prior=0.08):
    """Spread observation precision on the surface, then solve three axes."""
    if (
        radius <= 0.0
        or prior <= 0
        or len(mass) != len(v)
        or not np.isfinite(mass).all()
    ):
        raise ValueError("Expected finite per-vertex constraints and a positive radius")
    if not np.any(mass):
        return np.zeros_like(v)
    # Integrated line mass deposited at vertices. Divide by the local
    # represented area. A straight curve then has unit peak response on a
    # uniformly sampled plane, independent of resolution and object scale.
    area = np.zeros(len(v))
    a, b, c = v[t.T]
    part = np.linalg.norm(np.cross(a - b, a - c), axis=1) / 6.0
    for row in t.T:
        area += np.bincount(row, weights=part, minlength=len(v))
    if not np.all(area > 0):
        raise ValueError("Surface contains unrepresented vertices")
    kernel = average(t, len(v))
    steps = iterations(v, t, radius)
    combined = np.float32(np.column_stack([mass, area]))
    data = smooth(kernel, combined, steps)
    field = data[:, :9] * (np.sqrt(2.0 * np.pi) * radius / data[:, 9:])
    return system(field, prior).astype(v.dtype)


def recover(
    v,
    t,
    images,
    span,
    *,
    pitch=0.0058,
    radius=0.085,
    prior=0.105,
    minimum=0.067,
    band=0.024,
    vertical=0.72,
    front=2.2,
    max_step=0.063,
    **options,
):
    if min(span, pitch, radius, prior, minimum, band, max_step) <= 0.0:
        raise ValueError("Invalid spatial support")
    mass = np.zeros((len(v), 9), "f")
    report = {}
    for i, e in enumerate(images):
        result = bearings(
            e, v, t, span, pitch=pitch, minimum=minimum, band=band, **options
        )
        if result is None:
            continue
        tri, bary, axis, gap, weight, err, rim = result
        vert = abs(e.camera.R[2] @ images[0].camera.R[1])
        factor = e.gain * (front if i == 0 else 1.0 - (1.0 - vertical) * vert**2)
        contrib = records(axis, gap, weight * factor)
        for k in range(3):
            np.add.at(mass, tri[:, k], contrib * bary[:, k : k + 1])

        def stats(take):
            w = weight[take]
            if not np.any(w > 0.0):
                return []
            return [float(w.sum()), float(np.average(abs(err[take]), weights=w))]

        report[e.name] = dict(outer=stats(rim), occlusion=stats(~rim))
    dx = diffuse(v, t, mass, radius * span, prior=prior)
    length = np.linalg.norm(dx, axis=1) / max_step / span
    dx *= np.where(length > 1.0e-6, np.tanh(length) / np.maximum(length, 1.0e-6), 1.0)[
        :, None
    ]
    return dx, dict(views=report)
