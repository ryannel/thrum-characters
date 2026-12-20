"""Estimate a star-shaped attachment from the registered image outlines.

A near-side view locates the height. A crossing view measures the width.
Both use the same polar coordinate on a single 3D loop. This is separate
from the correspondence of observations on the skin and its closure.
"""

from dataclasses import replace
import numpy as np
from .cuff import modes


def circle(theta):
    return np.column_stack([np.cos(theta), np.sin(theta)])


def supports(images):
    # A level camera supplies a lower outline. A pole cannot establish one.
    cams = []
    for e in images:
        c = e.camera
        if abs(c.R[2, 1]) > 0.5 or c.R[1, 1] < 0.5:
            continue
        h, w = e.domain.shape
        y = h - 1 - np.argmax(e.domain[::-1], axis=0)
        valid = e.domain.any(0) & (y < h - 1)
        if valid.any():
            cams.append((c, y, valid))
    return cams


def projected(cams, xz, y, facing, top, *, power=6.0):
    """Observe the nearest side of the loop. Never borrow the far contour."""
    p = np.column_stack([xz[:, 0], y, xz[:, 1]])
    samples = []
    weights = []
    for c, rim, use in cams:
        q = c.project(p)
        u = q[:, 0]
        j = np.clip(np.floor(u).astype(int), 0, len(use) - 2)
        visible = (u >= 0) & (u <= len(use) - 1) & use[j] & use[j + 1]
        height = 0.5 + rim[j] + (rim[j + 1] - rim[j]) * (u - j)
        # One vertical world unit in the actual (possibly weak perspective) frame.
        y1 = c.project(p + np.array([0.0, 1.0, 0.0]))[:, 1]
        jacobian = np.maximum(0.25 * c.scale, q[:, 1] - y1)
        measured = y + (q[:, 1] - height) / jacobian
        near = np.maximum(0.0, facing @ c.R[2, [0, 2]]) ** power
        samples.append(measured)
        weights.append(near * visible * (measured < top))
    return np.stack(samples), np.stack(weights)


def recover(cuff, images, *, order=4, power=6.0, bend=0.052, noise=0.06, anchor=0.03):
    if min(order, bend, noise, power) <= 0 or anchor < 0:
        raise ValueError("Invalid terminal contour fit")
    cams = supports(images)
    # Repeated captures along the same sight line are one observation.
    axes = np.unique(np.round([c.R[2] for c, _, _ in cams], decimals=6), axis=0)
    if len(axes) < 3:
        raise ValueError("Insufficient independent contours")
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    a = modes(theta, order)
    span = cuff.span
    xz, y = cuff.coordinates(circle(theta))
    prev = y.copy()
    prior = np.linalg.lstsq(a, y, rcond=None)[0]
    facing = circle(theta) / cuff.radii
    facing = facing / np.linalg.norm(facing, axis=1, keepdims=True)
    k = np.repeat(np.arange(order + 1), 2)[1:]
    # A planar cut needs no penalty, only higher harmonics are suppressed.
    reg = np.diag((bend * np.maximum(0, k * k - 1)) ** 2)
    x = prior
    for _ in range(24):
        heights, weights = projected(cams, xz, y, facing, cuff.top, power=power)
        if not np.any(weights):
            raise ValueError("No support for terminal height")
        score = weights / np.hypot(1.0, (heights - y) / (noise * span))
        # Equalise influence across covered arcs, including nearly duplicated cameras.
        score /= np.maximum(1.0, weights.sum(0, keepdims=True))
        prior_weight = anchor * np.maximum(0.0, 1.0 - weights.sum(0))
        rhs = a.T @ ((score * heights).sum(0) + prior_weight * prev)
        system = a.T @ ((score.sum(0) + prior_weight)[:, None] * a) + len(y) * reg
        x = np.linalg.solve(system, rhs)
        y = np.minimum(a @ x, cuff.top - 0.045 * span)
    return x


def horizontal(images, span):
    cams = []
    for e in images:
        c = e.camera
        if abs(c.R[2, 1]) > 0.5 or c.R[1, 1] < 0.5:
            continue
        h, w = e.domain.shape
        u0 = np.argmax(e.domain, axis=1) - 0.5
        u1 = w - 0.5 - np.argmax(e.domain[:, ::-1], axis=1)
        valid = e.domain.any(1) & (u0 >= 0) & (u1 < w - 1.0)
        if valid.sum() > 1:
            cams.append((c, u0, u1, valid))
    return cams


def widths(cams, points, unit, span, *, inset=0.03):
    values = []
    weights = []
    for c, u0, u1, mask in cams:
        q = c.project(points)
        v = q[:, 1] - inset * span * c.scale
        jac = (c.project(points + unit * 0.001 * span) - q) / (0.001 * span * c.scale)
        side = jac[:, 0] >= 0.0
        # Estimate support at the nearest point of the silhouette, limiting
        # the influence of a camera that sees too little of a given ray.
        edge_points = []
        score = []
        y = np.where(mask)[0]
        if len(y) < 2:
            continue
        for u in (u0, u1):
            cloud = np.column_stack([u[y], y])
            ix = np.clip(np.searchsorted(y, np.rint(v)), 0, len(y) - 1)
            edge_points.append(cloud[ix])
            step = max(1, int(round(0.032 * span * c.scale)))
            d = (
                cloud[np.minimum(len(y) - 1, ix + step)]
                - cloud[np.maximum(0, ix - step)]
            )
            score.append(d[:, 1] / np.maximum(1.0, np.linalg.norm(d, axis=1)))
        edge = np.where(side[:, None], edge_points[1], edge_points[0])
        confidence = np.where(side, score[1], score[0])
        visible = (
            (v >= 0)
            & (v <= len(mask) - 1)
            & (abs(v - edge[:, 1]) < 0.17 * c.scale * span)
        )
        active = visible & (abs(jac[:, 0]) > 0.36)
        delta = (edge[:, 0] - q[:, 0]) / (c.scale * np.where(active, jac[:, 0], 1.0))
        values.append(delta)
        weights.append(abs(jac[:, 0]) ** 6 * active * confidence)
    if len(values) != len(cams) or not values:
        raise ValueError("No support for terminal width")
    return np.stack(values), np.stack(weights)


def find_radius(cuff, images, *, order=5, inset=0.05, stiffness=0.006, keep=0.005):
    """Fit the two visible extrema of each camera, not every nearby point.

    A sample inside the silhouette on a correctly measured cylinder must
    not move outward to meet the silhouette. At an extremum the change in
    the projecting angle has zero first derivative, so the radial component
    supplies the local linearization even on an asymmetric cut.
    """
    cams = horizontal(images, cuff.span)
    if len(cams) < 3 or min(order, inset, stiffness, keep) <= 0:
        raise ValueError("Insufficient views or invalid width settings")
    theta = np.arange(720) * np.pi / 360.0
    span = cuff.span
    xz, y = cuff.coordinates(circle(theta))
    center = cuff.center
    diff = xz - center
    r0 = np.linalg.norm(diff, axis=1)
    unit = diff / r0[:, None]
    p = np.column_stack([xz[:, 0], y, xz[:, 1]])
    directions = np.column_stack([unit[:, 0], np.zeros(len(y)), unit[:, 1]])
    a = modes(theta, order)
    k = np.repeat(np.arange(order + 1), 2)[1:]
    base = np.linalg.norm(circle(theta) * cuff.radii, axis=1)
    prior = r0 / base
    x = np.linalg.lstsq(a, prior, rcond=None)[0]
    reg = np.diag((stiffness * np.maximum(0, k * k - 1)) ** 2)
    lhs = (a.T @ a) * (keep / len(theta)) + reg
    rhs = a.T @ prior * (keep / len(theta))
    ii = np.repeat(np.arange(len(cams)), 2)
    for _ in range(14):
        r = (a @ x) * base
        points = p + (r - r0)[:, None] * directions
        idx = []
        for c, *_ in cams:
            u = c.project(points)[:, 0]
            idx.extend([u.argmin(), u.argmax()])
        idx = np.array(idx)
        displacement, weight = widths(
            cams, points[idx], directions[idx], span, inset=inset
        )
        delta = displacement[ii, np.arange(len(idx))]
        w = weight[ii, np.arange(len(idx))] / np.hypot(1.0, delta / (0.09 * span))
        if not w.any():
            raise ValueError("No visible horizontal contour")
        w /= len(idx)
        target = (r[idx] + delta) / base[idx]
        block = a[idx].T * w
        update = np.linalg.solve(lhs + block @ a[idx], rhs + block @ target)
        x = 0.55 * x + 0.45 * update
    return x


def fit_contours(cuff, images, *, height=None, width=None):
    """Fit height, then the radial extent at the observed heights."""
    target = replace(cuff, level=recover(cuff, images, **(height or {})))
    target.radial = find_radius(target, images, **(width or {}))
    if not np.isfinite(np.r_[target.radial, target.level]).all():
        raise ValueError("Invalid measured terminal contour")
    if (
        np.min(
            modes(np.linspace(-np.pi, np.pi, 128), (len(target.radial) - 1) // 2)
            @ target.radial
        )
        <= 0
    ):
        raise ValueError("Terminal bound is not star shaped")
    return target
