"""An orthogonal camera can measure the missing component of translation.

Projection constraints are local scalar equations. Solve in the null
direction of the camera facing the carrier. When two apparent widths
disagree, the reference supported by both sides of the object has more
influence. Neither camera is modified.
"""

import numpy as np
from base import unit, ramp
from depth.section import raster_camera
from depth.shell.outline import constraints
from depth.shell.envelope import interpolate
from depth.shell.occluding import outline
from depth.shell.contour_layers import boundary_rows
from depth.shell.field_axis import field_axis
from depth.shell.normal_fit import scalar


def side_camera(images, sign):
    across = sign * images[0].camera.R[0]
    cam = max((e.camera for e in images), key=lambda c: c.R[2] @ across)
    return cam if cam.R[2] @ across > 0.85 else None


def direction(camera, p, sign):
    a = camera.R[2]
    if not getattr(camera, "inverse_distance", 0.0):
        return np.broadcast_to(a * sign, p.shape)
    projected = camera.project(p)
    return sign * unit(camera.unproject(projected + [0.0, 0.0, 1.0]) - p)


def adjust(
    v,
    t,
    images,
    span,
    *,
    pitch=0.008,
    radius=0.16,
    penalty=0.134,
    reach=0.187,
    limit=0.123,
    angle=0.043,
    primary=1.6,
    rear=0.63,
    oblique=1.0,
    vertical=0.3,
    window=0.243,
    edge=0.41,
    gain=1.0,
    lift=0.0,
    reserve=0.016,
):
    rows = []
    report = {}
    carrier = field_axis(v, t, window * span)
    axis = images[0].camera.R[0]
    height = images[0].camera.R[1]
    measured = carrier @ axis
    for i, e in enumerate(images):
        c, m, sdf, z, *_ = constraints(e, pitch * span)
        a, b, h = images[0].camera.R @ e.camera.R[2]
        factor = e.gain * (primary if i == 0 else rear if h < -0.90 else oblique)
        factor *= 1.0 - (1.0 - vertical) * b**2
        if factor <= 0:
            continue
        hit, bc, d = raster_camera(
            c, np.float32(c.project(v)), t, *m.shape[::-1], exterior_only=True
        )
        pair = boundary_rows(
            e,
            outline(hit >= 0, d, c.scale),
            c,
            m,
            z,
            span,
            reach=reach,
            limit=limit,
            orientation=angle,
        )
        if pair is None:
            continue
        p, n, gap, w = pair
        report[e.name] = float(np.sum(w))
        if i == 0 and reserve:
            # Give a well-supported first outline progressively more
            # authority as it approaches its target pixel.
            w = w * (1.0 + reserve**2 / ((gap / span) ** 2 + reserve**2))
        rows.append((p, n, gap, factor * w))
    if not rows:
        return np.zeros_like(v), dict(views=report)
    dx = np.zeros_like(v)
    for sign in (-1.0, 1.0):
        cam = side_camera(images, sign)
        if cam is None:
            continue
        use = np.flatnonzero(measured * sign > edge)
        if not len(use):
            continue
        local = []
        for p, n, gap, w in rows:
            a = scalar(n, direction(cam, p, sign))
            grad = a[:, None] * axis
            if lift:
                grad += lift * (n @ height)[:, None] * height
            local.append((p, grad, gap, w))
        move = interpolate(v, local, radius * span, penalty, samples=2.3)[use]
        tangent = direction(cam, v[use], sign)
        dx[use] = (move @ axis)[:, None] * tangent + lift * (move @ height)[
            :, None
        ] * height
    force = ramp(edge, 0.87, np.abs(measured)) * gain
    return dx * force[:, None], dict(views=report)
