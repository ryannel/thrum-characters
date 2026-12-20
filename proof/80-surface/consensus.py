"""Track existing features across views before fitting their material relief.

A dense view has more samples of a patch than a grazing view. Estimate
one coherent screen translation with a precision per camera, then intersect
their projection equations in model coordinates. A depth value cannot pick
the camera placement or override a coherent measured image displacement.
"""

import cv2
import numpy as np
from base import ramp
from depth.section import raster_camera
from depth.shell.screen import differential, lowpass
from depth.shell.normal_fit import at_scale
from depth.shell.surface import normals
from raster import interp, sample
from base import unit
from bundle import correspondence
from surface_flow import walk, heat, moments, velocity, distribute


def tracking(x, t, n, e, span, *, pitch, spacing, band, options, match, feature):
    # Re-render natively. Filtering the reference and rendering directly
    # at the working resolution creates spurious motion on an exact mesh.
    c = e.camera
    _, target, reliable, _, ratio = at_scale(e, span * pitch)
    h, bc, _ = raster_camera(
        c, np.float32(c.project(x)), t, *e.z.shape[::-1], exterior_only=True
    )
    hit = h >= 0
    live = hit & (e.valid | ~e.domain)
    actual = np.zeros((*h.shape, 3), "f")
    actual[live] = unit(interp(n, t, h[live], bc[live])) @ np.float32(c.R.T)
    msize = target.shape[1::-1]
    actual = cv2.resize(actual, msize, interpolation=cv2.INTER_AREA)
    actual /= np.maximum(np.linalg.norm(actual, axis=2, keepdims=True), 0.001)
    visible = cv2.resize(np.float32(live), msize, interpolation=cv2.INTER_AREA) > 0.56
    source = reliable > 0.56
    size = span * c.scale * np.sqrt(float(np.prod(ratio)))
    delta = max(1, int(round(spacing * size)))
    offset = delta // 2
    ij = tuple(
        offset + k * delta for k in np.nonzero(visible[offset::delta, offset::delta])
    )
    data = np.zeros((len(x), 4), "f")
    if not len(ij[0]):
        return data, 0
    p = np.column_stack(ij[::-1]).astype("f")
    gap, conf = correspondence(actual, target, visible, source, p, size, **options)
    # Occlusion can remove the point altogether. An unmatched point
    # cannot act as an observation of zero motion.
    use = conf > 0.0
    use &= sample(np.float32(source), p + gap) > 0.6
    if not use.any():
        return data, 0
    # The motion belongs to an actual first hit at native resolution.
    xy = np.rint((p + 0.5) / ratio - 0.5).astype(int)
    use &= hit[tuple(xy[:, ::-1].T)]
    if not use.any():
        return data, 0
    idx = tuple(k[use] for k in ij)
    a = actual[idx]
    b = sample(target, p[use] + gap[use])
    align = np.sum(a * b, axis=1)
    w = conf[use] * (1.0 - match + match * ramp(-0.46, 0.82, align))
    if feature:
        # Only the existence of image structure affects precision.
        # The strength of a proposed motion never enters here.
        sigma = max(0.69, size * band)
        mu = lowpass(actual, visible, sigma)
        support = np.min(
            [
                cv2.GaussianBlur(np.float32(visible), (0, 0), sigma)[idx],
                np.linalg.norm(mu[idx], axis=1),
            ],
            axis=0,
        )
        w *= 1.0 - feature + feature * ramp(0.002, 0.076, 1.0 - support)
    v = gap[use] / (span * c.scale * ratio)
    row = np.column_stack([np.ones(len(w)), v, np.sum(v * v, axis=1)])
    native = tuple(xy[use, ::-1].T)
    distribute(
        data, t[h[native]], bc[native], row * (w * (span * delta / size) ** 2)[:, None]
    )
    return data, len(w)


def reliability(values, *, floor, spread):
    """Saturate support only after reducing a whole neighbourhood."""
    if floor <= 0 or spread <= 0:
        raise ValueError("Invalid precision scale")
    mass = np.maximum(0.0, values[:, 0])
    mean = values[:, 1:3] / np.maximum(1.0e-12, mass[:, None])
    var = np.maximum(
        0.0, values[:, 3] / np.maximum(1.0e-12, mass) - np.sum(mean * mean, axis=1)
    )
    w = mass / (mass + floor) / (1.0 + var / spread**2)
    return mean, w


def intersect(
    x,
    views,
    plate,
    span,
    *,
    front,
    back,
    poles,
    oblique,
    floor,
    spread,
    ridge,
    limit,
    robust,
    iterations,
):
    if min(front, back, poles, oblique, robust) < 0 or iterations < 1:
        raise ValueError("Invalid camera weights")
    basis = views[0].camera.R
    velocity3 = np.zeros_like(x, "f")
    items = []
    for i, e in enumerate(views):
        c = e.camera
        u, w, h = basis @ c.R[2]
        side = ramp(0.72, 0.975, abs(u))
        weight = (1.0 - side) * oblique + side
        if not i:
            weight = front
        elif h < -0.9:
            weight = back
        elif abs(w) > 0.68:
            weight = poles
        b, precision = reliability(plate[:, i, :], floor=floor, spread=spread)
        ids = np.flatnonzero(precision > 0.002)
        if not len(ids):
            continue
        axis = (
            np.stack(differential(c, np.float32(c.project(x[ids])))[:2], axis=1)
            / c.scale
        )
        items.append((ids, axis, b[ids], weight * precision[ids, None]))
    for k in range(iterations):
        acc = np.zeros((len(x), 9), "f")
        for ids, a, b, w in items:
            if k and robust:
                # Downweight only the inconsistent projected direction.
                # A horizontal disagreement need not invalidate height.
                residual = np.einsum("ijk,ik->ij", a, velocity3[ids]) - b
                w = w / np.hypot(1.0, residual / robust)
            acc[ids] += moments(a, b, np.broadcast_to(w, b.shape))
        velocity3 = velocity(acc, ridge, limit)
    return span * velocity3


def refine(
    v,
    t,
    images,
    span,
    *,
    pitch=0.009,
    spacing=0.04,
    band=0.052,
    options=None,
    match=0.43,
    feature=0.75,
    sigma=0.135,
    spread=0.071,
    floor=0.018,
    front=1.5,
    back=0.8,
    oblique=1.0,
    poles=0.24,
    ridge=0.117,
    limit=0.086,
    robust=0.047,
    iterations=2,
    ease=0.041,
    gain=0.85,
):
    if min(pitch, spacing, band, span, sigma) <= 0 or min(ease, gain) < 0:
        raise ValueError("Invalid spatial scale")
    if min(match, feature) < 0 or max(match, feature) > 1:
        raise ValueError("Invalid image confidence")
    g = walk(v, t)
    n = normals(v, t)
    fields = np.zeros((len(v), len(images), 4), "f")
    stats = {}
    for i, image in enumerate(images):
        frame, count = tracking(
            v,
            t,
            n,
            image,
            span,
            pitch=pitch,
            spacing=spacing,
            band=band,
            options=options or {},
            match=match,
            feature=feature,
        )
        fields[:, i, :] = frame
        stats[image.name] = count
    planes = heat(g, fields.reshape(len(v), -1) / g[1], sigma * span).reshape(
        fields.shape
    )
    del fields
    dx = intersect(
        v,
        images,
        planes,
        span,
        front=front,
        back=back,
        poles=poles,
        oblique=oblique,
        floor=floor,
        spread=spread,
        ridge=ridge,
        limit=limit,
        robust=robust,
        iterations=iterations,
    )
    return gain * heat(g, dx, ease * span), dict(samples=stats)
