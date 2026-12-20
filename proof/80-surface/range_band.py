"""Calibrated depth structure along the transverse sensors' own rays.

The low band of a relative depth camera is ambiguous. Carry a measured
difference through a fold, leaving the projected position of BOTH sides
in that sensor unchanged. A change at a contour shouldn't pinch a lip
or leave a copy of the old edge behind.
"""

import numpy as np
import cv2
from base import ramp
from raster import sample
from depth.shell.outline import constraints
from depth.shell.field_axis import field_axis
from depth.shell.match import raster_normals
from depth.shell.surface import normals
from transverse import rays


def blur(a, sigma):
    return cv2.GaussianBlur(np.float32(a), (0, 0), max(0.55, sigma))


def mean(a, weight, sigma):
    den = blur(weight, sigma)
    return blur(weight * a, sigma) / np.maximum(den, 1.0e-6), den


def signal(
    target,
    rendered,
    measured,
    actual,
    source,
    seen,
    size,
    *,
    window=0.27,
    sigma=0.060,
    robust=0.064,
    trim=0.137,
    steep=0.35,
    anchor=0.0,
    reliability=0.38,
):
    """Estimate a robust low-frequency offset and a supported range band."""
    # All distances arrive in units of one span and are sampled at a common pitch.
    valid = source & seen
    difference = np.where(valid, target - rendered, 0.0)
    w = valid.astype("f") * ramp(
        0.0, 0.63, np.minimum(actual[:, :, 2], measured[:, :, 2])
    )
    total = w.copy()
    for _ in range(3):
        bias, mass = mean(difference, total, window * size)
        total = w / (1.0 + ((difference - bias) / robust) ** 2)
    raw = difference - (1.0 - anchor) * bias
    # A true depth discontinuity can be on opposite sides in two images.
    # Discount those rays, not the whole neighbourhood.
    support = valid.astype("f") * (steep + (1.0 - steep) * w)
    support /= 1.0 + ((difference - bias) / trim) ** 4
    movement, density = mean(raw, support, sigma * size)
    weight = ramp(0.05, reliability, density) * ramp(0.008, 0.22, mass)
    return movement * weight


def correct(
    v,
    t,
    images,
    span,
    *,
    pitch=0.0065,
    regularity=0.235,
    threshold=0.57,
    angle=0.91,
    depth=0.28,
    limit=0.085,
    gain=0.95,
    hold=0.0,
    **params,
):
    ref = images[0].camera
    n = normals(v, t)
    guide = field_axis(v, t, span * regularity)
    dx = np.zeros_like(v)
    stats = {}
    primary = ref.R[0]
    for e in images[1:]:
        side = e.camera.R[2] @ primary
        if abs(side) < angle:
            continue
        side = np.sign(side)
        c, m, sdf, z, normal, valid, ratio = constraints(e, pitch * span)
        actual, seen, d = raster_normals(c, m.shape[::-1], v, t, n, exterior_only=True)
        s = signal(
            z / span,
            d / span,
            normal,
            actual,
            (valid > 0.55) & m,
            seen,
            span * c.scale,
            **params,
        )
        p = c.project(v)
        q = p[:, :2]
        value = sample(s, q)
        distance = sample(np.where(seen, d, -10000.0), q, cv2.INTER_NEAREST) - p[:, 2]
        move = ramp(threshold, 0.96, guide @ primary * side)
        move *= ramp(depth, 0.05, distance / span) * ramp(-0.2, -0.01, distance / span)
        val = gain * limit * np.tanh(value / limit) * move
        if hold:
            val *= 1.0 - hold * ramp(0.28, 0.92, np.abs(guide @ ref.R[2]))
        dx += rays(c, v) * (span * val[:, None])
        mask = move > 0.3
        stats[e.name] = (
            np.percentile(np.abs(val[mask]) * span, [50, 90, 100]).tolist()
            if mask.any()
            else []
        )
    return dx, stats
