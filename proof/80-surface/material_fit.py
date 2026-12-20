"""One-to-one observations for a surface fit.

A camera can constrain the tangent at a point only when both images see the
same layer. Use bidirectional tracks to recover this correspondence, irrespective
of its location in the image. Assign measured vectors only to the actual first
hit. The exported surface does not contain a displacement or a shading map.
Scoring uses raw rays and never calls this module.
"""

import numpy as np
import cv2
from base import unit, ramp
from raster import interp
from depth.section import raster_camera
from depth.shell.outline import constraints
from depth.shell.match import grid, jacobian, dot
from depth.shell.screen import lowpass
from depth.shell.normal_fit import scalar
from depth.shell.layer_support import consistency
from bundle import correspondence


def matches(
    render,
    observed,
    visible,
    source,
    size,
    *,
    spacing=0.027,
    regularity=0.077,
    stiffness=0.033,
    amplitude=1.0,
    fidelity=0.12,
    native=0.0,
    options=None,
):
    """Match displacements only where a patch supports the same motion.

    The reverse track, spatial dispersion and the determinant bound reject
    implausible matches. No new track crosses a crop or unsampled background.
    """
    if (
        amplitude < 0
        or spacing <= 0
        or regularity <= 0
        or stiffness < 0
        or fidelity <= 0
        or not 0 <= native <= 1
    ):
        raise ValueError("Invalid tracking parameters")
    h, w = visible.shape
    if size > 88:
        factor = 84 / size
        dims = tuple(np.maximum(3, np.round(np.array([w, h]) * factor)).astype(int))

        def shrink(field):
            return cv2.resize(np.float32(field), dims, interpolation=cv2.INTER_AREA)

        vis = shrink(visible) > 0.65
        src = shrink(source) > 0.65
        coords, valid = matches(
            unit(shrink(render)),
            unit(shrink(observed)),
            vis,
            src,
            size * factor,
            spacing=spacing,
            regularity=regularity,
            stiffness=stiffness,
            amplitude=amplitude,
            fidelity=fidelity,
            native=native,
            options=options,
        )
        disp = coords - grid(vis.shape)
        coarse = cv2.resize(disp, (w, h), interpolation=cv2.INTER_LINEAR)
        coarse *= np.float32([w / dims[0], h / dims[1]])
        return grid(visible.shape) + coarse, cv2.resize(valid, (w, h))
    step = max(1, int(round(size * spacing)))
    pts = grid(visible.shape)
    if np.array_equal(render, observed) and np.array_equal(source, visible):
        return pts, np.float32(visible)
    take = visible[::step, ::step]
    coords = pts[::step, ::step][take]
    gap, wgt = correspondence(
        render, observed, visible, source, coords, size, **(options or {})
    )
    field = np.zeros((*take.shape, 4), "f")
    field[take] = np.column_stack(
        [gap * wgt[:, None], np.sum(gap**2, axis=1) * wgt, wgt]
    )
    sigma = max(0.64, size * regularity / step)
    mean = cv2.GaussianBlur(field, (0, 0), sigma)
    mass = mean[:, :, 3]
    motion = mean[:, :, :2] / np.maximum(0.00001, mass[:, :, None])
    var = np.maximum(
        0.0, mean[:, :, 2] / np.maximum(0.00001, mass) - dot(motion, motion)
    )
    strength = mass / (mass + max(1.0e-6, stiffness))
    support = strength / np.sqrt(1.0 + var / (fidelity * size) ** 2)
    shift = np.dstack([motion * strength[:, :, None], support])
    if step > 1:
        shift = cv2.remap(
            shift, pts / step, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    displacement = np.ascontiguousarray(shift[:, :, :2]) * amplitude
    area = jacobian(displacement)
    weight = ramp(0.12, 0.58, area) * ramp(3.2, 1.58, area) * shift[:, :, 2]
    return pts + displacement, native + (1.0 - native) * weight


def accumulate(
    x,
    t,
    e,
    n,
    guide,
    span,
    pitch,
    margin,
    power,
    *,
    depth_scale,
    band,
    tilt,
    facing,
    layers,
    association,
):
    c, mask, sdf, z, target, ok, _ = constraints(e, pitch * span)
    face, uv, depth = raster_camera(
        c, np.float32(c.project(x)), t, *mask.shape[::-1], exterior_only=True
    )
    visible = face >= 0
    source = mask & (ok > 0.55)
    local = np.zeros_like(target)
    local[visible] = unit(interp(n, t, face[visible], uv[visible])) @ np.float32(c.R.T)
    size = span * c.scale
    params = association.copy()
    max_change = params.pop("angle", 0.76)
    balance = params.pop("balance", 0.44)
    coordinate, trust = matches(local, target, visible, source, size, **params)

    def take(value):
        return cv2.remap(np.float32(value), coordinate, None, cv2.INTER_LINEAR)

    desired = take(target)
    overlap = visible & (take(source) > 0.99)
    measured = take(z)
    observed = unit(desired)
    dz = measured - depth
    cert = consistency(measured, depth, overlap, span, c.scale, **layers)
    confidence = trust * overlap * ramp(0.0, 0.68, observed[:, :, 2]) * cert
    if margin:
        confidence *= ramp(0.0, margin, take(sdf) / size)
    diff = observed - local
    if max_change:
        confidence *= ramp(-0.4, 0.4, dot(observed, local)) / np.hypot(
            1.0, np.linalg.norm(diff, axis=2) / max_change
        )
    if band and tilt != 1:
        diff -= (1.0 - tilt) * lowpass(diff, overlap, max(0.7, size * band))
    confidence *= 1.0 / (1.0 + (dz / (depth_scale * span)) ** 2)
    result = np.zeros((len(x), 6), "f")
    ids = np.flatnonzero(overlap)
    if not len(ids):
        return ids, np.zeros(0), x[:0], np.zeros(0), 0
    axis = unit(guide * (1.0 - facing) + n * facing)
    ray = np.float32(c.R[2])
    if getattr(c, "inverse_distance", 0.0):
        ray = np.float32(unit(c.unproject(c.project(x) + [0.0, 0.0, 1.0]) - x))
    inc = np.clip(scalar(axis, ray) if ray.ndim == 2 else axis @ ray, 0.0, 1.0)
    for start in range(0, len(ids), 160000):
        p = ids[start : start + 160000]
        tri = t[face.ravel()[p]]
        bar = uv.reshape(-1, 2)[p]
        w = np.column_stack([1.0 - bar.sum(1), bar])
        seen = local.reshape(-1, 3)[p]
        delta = diff.reshape(-1, 3)[p]
        delta -= scalar(delta, seen)[:, None] * seen
        delta = delta @ np.float32(c.R)
        cosine = np.maximum(0.0, np.sum(inc[tri] * w, axis=1))
        mass = (
            confidence.ravel()[p]
            * (cosine**power)
            * np.clip(seen[:, 2] * 1.8, 0.0, 1.0) ** balance
        )
        row = np.column_stack(
            [
                np.ones(len(p), "f"),
                mass,
                delta * mass[:, None],
                mass * dz.ravel()[p] * cosine,
            ]
        )
        for k in range(3):
            np.add.at(result, tri[:, k], row * w[:, k, None])
    count, w = result[:, :2].T
    sel = np.flatnonzero(w > 1.0e-10)
    return (
        sel,
        e.gain * w[sel] / np.maximum(count[sel], 1.0),
        result[sel, 2:5] / w[sel, None],
        result[sel, 5] / w[sel],
        len(ids),
    )
