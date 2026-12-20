"""Couple a visible ridge to one piece of material across all cameras.

Measure displaced turning of the normal field using moments of like-oriented
features. A steep change need not be at exactly the same range or pixel in
the two images. A single smooth 3-D correction must explain all the measured
2-D shifts. Neither a reference nor a camera is edited.
"""

import numpy as np
import cv2
from base import unit, ramp
from depth.shell.screen import differential, lowpass
from depth.shell.field_axis import field_axis
from depth.shell.match import raster_normals
from depth.shell.outline import constraints
from depth.shell.surface import normals
from depth.shell.envelope import interpolate


def turns(field, mask, sigma, orient, *, low, power, local):
    mean = lowpass(field, np.float32(mask), sigma)
    # A lit-facing turn and the opposite side of the same fold have
    # opposite sign. Keep their masses separate at all survey scales.
    for direction in orient:
        raw = field[:, :, :2] @ direction
        high = raw - mean[:, :, :2] @ direction
        confidence = ramp(low * 0.6, low * 1.6, high) * ramp(-0.03, 0.44, raw)
        yield (
            mask
            * confidence
            * np.maximum(0.0, (1.0 - local) * raw + local * high) ** power
        )


def summary(a, x, y, window):
    # Subtract the origin before computing the first moments.
    mass, tx, ty = cv2.split(
        cv2.GaussianBlur(np.float32(np.stack((a, x * a, y * a), -1)), (0, 0), window)
    )
    return mass, np.stack((tx, ty), -1) / np.maximum(0.000001, mass[:, :, None])


def transport(
    source,
    seen,
    reference,
    support,
    size,
    *,
    window=0.20,
    local=0.44,
    cutoff=0.21,
    sigma=0.135,
    power=2.0,
    contrast=0.008,
    reach=0.175,
    angles=4,
):
    if min(window, sigma, size, power, cutoff, contrast, reach) <= 0.0 or angles < 4:
        raise ValueError("Invalid normal support")
    y, x = np.indices(seen.shape, dtype="f") / size
    y -= seen.shape[0] / (2.0 * size)
    x -= seen.shape[1] / (2.0 * size)
    directions = np.arange(angles) * 2 * np.pi / angles
    directions = np.float32(np.column_stack((np.cos(directions), np.sin(directions))))

    def measure(data, mask):
        return turns(
            data,
            mask,
            max(0.7, size * sigma),
            directions,
            low=cutoff,
            power=power,
            local=local,
        )

    mass = np.zeros(seen.shape, "f")
    shift = np.zeros((*seen.shape, 2), "f")
    for a, b in zip(measure(source, seen), measure(reference, support)):
        if not (a.any() and b.any()):
            continue
        solution = max(0.8, size * window)
        ma, ca = summary(a, x, y, solution)
        mb, cb = summary(b, x, y, solution)
        common = 2.0 * np.minimum(ma, mb) / np.maximum(1.0e-6, ma + mb)
        certainty = np.sqrt(ma * mb)
        weight = a * common * certainty / (contrast + certainty)
        gap = cb - ca
        weight *= np.exp(-0.5 * np.sum(gap**2, axis=2) / reach**2)
        shift += weight[:, :, None] * gap
        mass += weight
    return shift / np.maximum(mass[:, :, None], 0.000001), mass


def update(
    v,
    t,
    images,
    span,
    *,
    pitch=0.009,
    radius=0.158,
    sample=0.014,
    limit=0.098,
    front=2.6,
    back=0.45,
    meridian=1.0,
    oblique=1.0,
    poles=0.11,
    penalty=0.041,
    regularity=0.224,
    threshold=0.34,
    restrict=True,
    **kw,
):
    n = normals(v, t)
    ref = images[0].camera
    rows = []
    report = {}
    for i, e in enumerate(images):
        look = abs(e.camera.R[2] @ ref.R.T)
        cross = ramp(0.74, 0.964, look[0])
        base = meridian * cross + (1.0 - cross) * oblique
        if i == 0:
            base = front
        elif e.camera.R[2] @ ref.R[2] < -0.88:
            base = back
        if not e.silhouette:
            base *= poles
        if base <= 0.0:
            continue
        c, mask, sdf, z, target, valid, ratio = constraints(e, pitch * span)
        actual, seen, d = raster_normals(
            c, mask.shape[::-1], v, t, n, exterior_only=True
        )
        size = span * c.scale
        gap, mass = transport(actual, seen, target, mask & (valid > 0.55), size, **kw)
        stride = max(1, int(round(sample * size)))
        good = seen & (mass > 0.0008)
        y, x = np.nonzero(good[::stride, ::stride])
        x *= stride
        y *= stride
        if len(y) == 0:
            continue
        q = np.stack([x, y, d[y, x]], axis=1)
        p = c.unproject(q)
        a, b, ray = differential(c, q)
        axes = np.stack((a, b), 1)
        length = np.maximum(0.000001, np.linalg.norm(axes, axis=2))
        shift = gap[y, x] * size / length
        w = (
            mass[y, x]
            * stride**2
            / np.maximum(0.000001, np.linalg.norm(np.cross(a, b), axis=1))
        )
        w *= base * e.gain / (radius * span * np.sqrt(2 * np.pi))
        movement = span * limit * np.tanh(shift / (limit * span))
        # Sample only where the corresponding node has position and
        # orientation information. A weaker view may still supply a
        # larger component along a different observable axis.
        for j in (0, 1):
            rows.append((p, unit(axes[:, j]), movement[:, j], w))
        report[e.name] = dict(
            votes=len(x),
            weight=float(w.sum()),
            motion=np.percentile(np.linalg.norm(movement, axis=1), [50, 90]).tolist(),
        )
    if not rows:
        return np.zeros_like(v), report
    dx = interpolate(v, rows, radius * span, penalty)
    if restrict:
        guide = field_axis(v, t, regularity * span)
        dx *= ramp(threshold, 0.83, np.abs(guide @ ref.R[0]))[:, None]
    return dx, report
