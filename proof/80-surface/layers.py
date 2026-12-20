"""Locate and align coherent changes of layer on a single shared surface.

A smoothed edge can carry the same depth drop as a hard occlusion. Search
across a physical distance and locate the peak inside it. The actual change
is propagated to the foreground thickness, so moving a visible rim does
not leave a second one behind it.
"""

import cv2
import numpy as np
from base import unit, ramp
from depth.section import raster_camera
from depth.shell.occluding import Contour, links
from depth.shell.outline import constraints
from depth.shell.envelope import interpolate
from depth.shell.normal_fit import scalar
from depth.registration import distance
from depth.shell.field_axis import field_axis


def detect(z, mask, c, span, *, scale=0.014, drop=0.083, margin=0.0, sharp=0.0):
    """Signed gradient peaks at the source's physical sampling scale."""
    sigma = max(0.68, c.scale * span * scale)

    def blur(a):
        return cv2.GaussianBlur(np.float32(a), (0, 0), sigma)

    support = blur(mask)
    field = blur(np.where(mask, z, 0.0)) / np.maximum(support, 0.0001)
    g = np.stack(
        [-cv2.Sobel(field, cv2.CV_32F, i, 1 - i, scale=0.125) for i in (1, 0)], axis=2
    )
    strength = np.linalg.norm(g, axis=2)
    # Response to a single step after convolution by a normalized Gaussian.
    jump = strength * (np.sqrt(2 * np.pi) * sigma)
    large = (jump >= drop * span) & (support > 0.97) & mask

    def maxima(a):
        return cv2.dilate(np.float32(strength), np.ones(a, "uint8")) == strength

    use = large & np.where(
        abs(g[:, :, 0]) > abs(g[:, :, 1]), maxima((1, 3)), maxima((3, 1))
    )
    y, x = np.nonzero(use)
    p = np.column_stack([x, y]).astype("f")
    u = unit(g[y, x])
    level = jump[y, x]

    def take(img, d):
        q = p + d * u
        if not len(q):
            return np.empty(0, "f")
        return cv2.remap(img, q[:, None], None, cv2.INTER_LINEAR).ravel()

    left, center, right = [take(strength, k) for k in (-1.0, 0.0, 1.0)]
    eps = 0.5 * (right - left) / np.maximum(0.00001, 2 * center - left - right)
    uv = p + u * np.clip(eps, -0.7, 0.7)[:, None]
    near = take(field, -2.0 * sigma)
    far = take(field, 2.0 * sigma)
    size = near - far
    confidence = ramp(0.72, 1.52, size / (span * drop))
    confidence *= ramp(0.68, 0.98, take(support, -1.7 * sigma)) * ramp(
        0.68, 0.98, take(support, 1.7 * sigma)
    )
    if margin:
        border = distance(mask)[y, x] / (span * c.scale)
        confidence *= ramp(0.3 * margin, margin, border)
    if sharp:
        # A steep, continuous slope has a similar derivative in adjacent
        # strips. An interior jump decays rapidly on both sides.
        base = 0.5 * (take(strength, 2.4 * sigma) + take(strength, -2.4 * sigma))
        excess = 1.0 - base / np.maximum(center, 0.0001)
        confidence *= ramp(0.0, sharp, excess)
    confidence *= np.max(np.abs(u), axis=1)
    w = confidence / c.scale
    ok = (confidence > 0.01) & (level > 0.0)
    return Contour(uv[ok], u[ok], near[ok], size[ok], w[ok])


def pairs(model, observed, c, span, *, reach, angle, limit, radius, thickness):
    if not len(model.xy) or not len(observed.xy):
        return
    f, d, x = links(model, observed, span * c.scale * angle)
    r, g, y = links(observed, model, span * c.scale * angle)
    i = np.r_[np.arange(len(f)), r]
    j = np.r_[f, np.arange(len(r))]
    displacement = np.r_[d, g] / c.scale
    similarity = np.r_[x, y]
    weight = 0.5 * np.r_[model.area, observed.area] * ramp(0.18, 0.92, similarity)
    weight *= np.exp(-0.5 * (displacement / (span * reach)) ** 2)
    size = np.minimum(model.jump[i], observed.jump[j]) / np.maximum(
        model.jump[i], observed.jump[j]
    )
    weight *= np.sqrt(size)
    valid = weight > 1.0e-6
    i, j, weight = i[valid], j[valid], weight[valid]
    start = model.xy[i]
    end = observed.xy[j]
    view = unit(model.direction[i] + observed.direction[j])
    normal = view[:, 0, None] * c.R[0] - view[:, 1, None] * c.R[1]
    near = model.near[i]
    q = c.unproject(np.column_stack([end, near]))
    ray = unit(c.unproject(np.column_stack([end, near + span * 0.025])) - q)
    axis = unit(normal - ray * scalar(ray, normal)[:, None])
    gap = scalar(q - c.unproject(np.column_stack([start, near])), axis)
    target = span * limit * np.tanh(gap / (span * limit))
    count = int(np.ceil(thickness / radius))
    for k in range(-1, count + 1):
        fraction = k * radius
        point = c.unproject(np.column_stack([start, near - span * fraction]))
        shape = ramp(1.05, 0.3, fraction * span / model.jump[i])
        if k < 0:
            shape *= 0.46
        w = weight * shape * np.exp(-0.5 * (fraction / thickness) ** 2)
        yield point, axis, target, w


def refine(
    v,
    t,
    images,
    span,
    *,
    pitch=0.0058,
    radius=0.077,
    angle=0.043,
    reach=0.108,
    limit=0.049,
    thickness=0.19,
    penalty=0.32,
    oblique=0.12,
    poles=0.05,
    primary=1.0,
    back=0.33,
    scale=0.013,
    drop=0.104,
    position=1.0,
    shrink=1.0,
    margin=0.0,
    sharp=0.0,
    coverage=0.0,
    channel=0.0,
    cardinal=0.68,
    lock=False,
):
    ref = images[0].camera
    rows = []
    report = {}
    for i, e in enumerate(images):
        axis = e.camera.R[2] @ ref.R.T
        side_confidence = ramp(cardinal, 0.95, abs(axis[0]))
        weight = e.gain * side_confidence
        if i == 0:
            weight = e.gain * primary
        else:
            weight += (
                e.gain
                * max(0.0, 1.0 - side_confidence)
                * (
                    back * ramp(0.7, 1.0, -axis[2])
                    + poles * ramp(0.7, 1.0, abs(axis[1]))
                    + oblique * ramp(0.95, 0.74, np.max(abs(axis)))
                )
            )
        if weight < 0.001:
            continue
        c, mask, sdf, z, n, valid, ratio = constraints(e, pitch * span)
        hit, bc, d = raster_camera(
            c, np.float32(c.project(v)), t, *mask.shape[::-1], exterior_only=True
        )
        a = detect(
            d, hit >= 0, c, span, scale=scale, drop=drop, margin=margin, sharp=sharp
        )
        b = detect(
            z,
            (valid > 0.65) & mask,
            c,
            span,
            scale=scale,
            drop=drop,
            margin=margin,
            sharp=sharp,
        )
        for p, normal, goal, w in pairs(
            a,
            b,
            c,
            span,
            reach=reach,
            angle=angle,
            limit=limit,
            radius=radius,
            thickness=thickness,
        ):
            if position != 1.0:
                goal *= np.where(goal < 0, 1.0, position)
            if shrink != 1:
                goal *= np.where(goal > 0, 1.0, shrink)
            rows.append((p, normal, goal, w * weight))
        report[e.name] = [len(a.xy), len(b.xy)]
    if not rows:
        return np.zeros_like(v), report
    dx = interpolate(v, rows, radius * span, penalty, samples=2.3)
    if coverage > 0.0:
        sweep = field_axis(v, t, span * coverage)
        side = abs(sweep @ ref.R[0])
        dx *= ramp(channel, 0.86, side)[:, None]
    if lock:
        from transverse import rays

        dx = rays(ref, np.float64(v)) * (dx @ ref.R[2])[:, None]
    return dx, report
