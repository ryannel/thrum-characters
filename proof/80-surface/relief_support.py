"""Remove a shape change only where a direct view contradicts it.

Each fixed sensor supplies its own signed relief error. The weights use the
registered normal map, rendered vertex normals and a low-frequency viewing
direction. A thin protrusion facing the camera cannot vote itself into being
the only reliable surface. Measurements are lifted to the actual first hit.
No spatial coordinate or anatomical label enters selection.
"""

import cv2
import numpy as np
from base import unit, ramp
from depth.section import raster_camera
from depth.shell.field_axis import field_axis
from dataclasses import replace
from depth.shell.normal_fit import scalar, at_scale
from depth.shell.screen import differential
from depth.shell.surface import normals
from raster import interp
from surface_flow import distribute, walk, heat


def mean(values, valid, sigma):
    w = np.float32(valid)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    if values.ndim == 3:
        w = w[:, :, None]
        norm = den[:, :, None]
    else:
        norm = den
    num = cv2.GaussianBlur(np.float32(values * w), (0, 0), sigma)
    return num / np.maximum(norm, 1.0e-6), den


def band(z, weight, fine, coarse):
    """High pass twice to reject local tilt and constant curvature bias."""
    if not 0 < fine < coarse:
        raise ValueError("Invalid scale separation")
    small, lo = mean(z, weight, fine)
    large, hi = mean(small, lo, coarse)
    bend = small - large
    drift, _ = mean(bend, lo, coarse)
    return bend - drift, lo, hi


def variation(normals, mask, radius):
    # For unit vectors E|n-mean(n)|^2 = 1 - |mean(n)|^2.
    avg, _ = mean(normals, mask, radius)
    return np.sqrt(np.maximum(0.0, 1.0 - np.sum(avg * avg, axis=2)))


def residual(
    target,
    model,
    observed,
    actual,
    mask,
    size,
    *,
    radius=0.087,
    fine=0.016,
    coarse=0.157,
    noise=0.075,
):
    """Reliable signed change of range where excess bending is resolved.

    Inputs are in spans. The two maps must be on the very same pixel grid.
    The reference mask is never altered. Unsupported neighbours give no vote.
    """
    if size <= 0 or noise <= 0 or radius <= 0:
        raise ValueError("Invalid support scale")
    r = max(0.65, size * radius)
    source = variation(observed, mask, r)
    measured = variation(actual, mask, r)
    # Certainty derives from the absence of a comparable measured bend.
    # An equal or stronger source feature is evidence against flattening.
    excess = np.maximum(0.0, measured - source)
    active = (excess**2 / (excess**2 + noise**2)) * np.minimum(
        1.0, 2.0 * excess / (measured + source + noise)
    )
    z = np.where(mask, target - model, 0.0)
    sharp = max(0.6, size * fine)
    broad = max(1.0, size * coarse)
    # Estimate the broad sensor offset robustly before applying the band.
    offset, _ = mean(z, mask, broad)
    weight = mask / (1.0 + ((z - offset) / coarse) ** 4)
    dz, near, far = band(z, weight, sharp, broad)
    w = mask * ramp(0.55, 0.95, near) * ramp(0.38, 0.93, far)
    return dz, w, active, source, measured


def votes(x, t, n, guide, e, span, *, pitch, power, **settings):
    # First hit at reference resolution, then the same pixel-area filter on
    # both images. Rasterising already at working scale moves a curved edge
    # even when the mesh is exactly the one that generated the source.
    c = e.camera
    h, bc, d = raster_camera(
        c, np.float32(c.project(x)), t, *e.z.shape[::-1], exterior_only=True
    )
    visible = (h >= 0) & e.domain & e.valid
    data = np.zeros((len(x), 3), "f")
    if not visible.any():
        return data, 0
    a = np.zeros_like(e.normal, dtype="f")
    a[visible] = unit(interp(np.float32(n @ c.R.T), t, h[visible], bc[visible]))
    src = replace(e, valid=visible)
    rendered = replace(src, normal=a, z=d)
    z, normal, valid, _, ratio = at_scale(src, pitch * span)
    model_z, model_n, _, _, _ = at_scale(rendered, pitch * span)
    use = valid > 0.85
    ij = np.where(use)
    centres = np.rint((np.column_stack(ij[::-1]) + 0.5) / ratio - 0.5).astype(int)
    ok = visible[tuple(centres[:, ::-1].T)]
    if not ok.any():
        return data, 0
    p = centres[ok]
    q = tuple(p[:, ::-1].T)
    ij = tuple(k[ok] for k in ij)
    size = span * c.scale * np.sqrt(float(np.prod(ratio)))
    dz, w, active, source, model = residual(
        z / span, model_z / span, normal, model_n, use, size, **settings
    )
    # Area, viewing direction and local support are independent of whether
    # a camera asks for a change. Zero proposals from clear views still count.
    local = unit(interp(guide, t, h[q], bc[q]))
    _, _, ray = differential(c, np.column_stack([p, d[q]]))
    direction = scalar(local, unit(ray))
    face = scalar(np.float32(normal[ij] @ c.R), unit(ray))
    quality = np.clip(direction, 0.0, 1.0) ** power * ramp(0.12, 0.7, face)
    precision = w[ij] * quality / (size * size)
    height = scalar(local, ray) * dz[ij]
    vals = np.stack(
        [precision, precision * active[ij], precision * height * active[ij]], axis=1
    )
    distribute(data, t[h[q]], bc[q], vals)
    return data, int(np.sum(precision > 0))


def fair(
    v, t, g, axis, gate, span, *, sweep=0.065, soft=0.028, tangent=0.44, baseline=0.07
):
    """Suppress a displaced fold without expanding a local misregistration.

    Estimate the departure from the macroscopic sheet in surface coordinates.
    A second filter subtracts translation, tilt and smooth curvature. The
    motion field is strongest where several near-normal views are flatter.
    Include tangential redistribution to keep edges from bunching up.
    """
    use = ramp(baseline, 1.0 - baseline, heat(g, gate, soft * span))
    if not use.any():
        return np.zeros_like(v)
    p = np.float32((v - v.mean(0)) / span)
    q = heat(g, p, sweep * span) - p
    k = scalar(q, axis)
    d = k - heat(g, k, sweep * span)
    # Tangential motion is much more local than the normal correction.
    r = heat(g, p, soft * span * 0.52) - p
    r -= scalar(r, axis)[:, None] * axis
    return (d[:, None] * axis + tangent * r) * use[:, None]


def correct(
    v,
    t,
    images,
    span,
    *,
    pitch=0.007,
    guide=0.137,
    power=3.0,
    ease=0.018,
    gain=1.0,
    limit=0.06,
    resolve=None,
    data_fraction=0.18,
    **settings,
):
    if min(span, pitch, guide, limit, power) <= 0 or min(ease, gain) < 0:
        raise ValueError("Invalid surface correction")
    n = normals(v, t)
    axis = field_axis(v, t, span * guide)
    fields = np.zeros((len(v), 3), "f")
    seen = {}
    for e in images:
        obs, seen[e.name] = votes(
            v, t, n, axis, e, span, pitch=pitch, power=power, **settings
        )
        fields += obs
    g = walk(v, t)
    field = heat(g, fields / g[1], ease * span) * span**2
    gate = field[:, 1] / np.maximum(0.05, field[:, 0])
    shift = field[:, 2] / np.maximum(0.05, field[:, 0])
    delta = axis * shift[:, None]
    if resolve is not None:
        baseline = fair(v, t, g, axis, gate, span, **resolve)
        delta = data_fraction * delta + (1.0 - data_fraction) * baseline
    magnitude = np.linalg.norm(delta, axis=1)
    scale = (
        gain
        * span
        * limit
        * np.tanh(magnitude / limit)
        / np.maximum(1.0e-10, magnitude)
    )
    delta = delta * scale[:, None]
    return np.float32(delta), dict(
        votes=seen,
        affected=int((gate > 0.25).sum()),
        peak=float(gate.max()),
        maxMm=float(np.linalg.norm(delta, axis=1).max()),
    )
