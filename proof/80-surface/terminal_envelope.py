"""Experimental joint outline fit for the end of an open surface.

The bottom of a *closed* object can be set by either arc of its boundary.
Trace the visible envelope in each column, changing owner when arcs cross.
Fit a smooth 3-D displacement of a single loop, never an image correction.
No change is made to the interior outside the attachment's support.
"""

import numpy as np
from scipy.spatial import cKDTree
import cv2
from depth.shell.screen import differential
from depth.shell.boundary import loop
from depth.shell.cuff import modes


def envelope(points, width):
    """Sample a periodic projected polyline at integer pixel centres.

    Half-open horizontal spans assign a shared endpoint to just one
    segment. Return both contributing indices and the subpixel weights.
    """
    u, v = points[:, :2].T
    j = np.roll(np.arange(len(u)), -1)
    lo = np.clip(np.ceil(np.minimum(u, u[j])).astype(int), 0, width)
    hi = np.clip(np.ceil(np.maximum(u, u[j])).astype(int), 0, width)
    counts = hi - lo
    i = np.repeat(np.arange(len(u)), counts)
    x = np.arange(len(i)) + (hi - np.cumsum(counts))[i]
    jj = j[i]
    du = u[jj] - u[i]
    w = (x - u[i]) / du
    y = v[i] + w * (v[jj] - v[i])
    pick = np.lexsort((-y, x))
    a = pick[np.flatnonzero(np.diff(np.r_[-1, x[pick]]))]
    return (
        x[a],
        y[a],
        np.column_stack([i[a], jj[a]]),
        np.column_stack([1 - w[a], w[a]]),
        ((v[jj] - v[i]) / du)[a],
    )


def last(mask):
    h, _ = mask.shape
    valid = mask.any(0) & ~mask[-1]
    return h - 0.5 - np.argmax(mask[::-1], axis=0), valid


def row_terms(p, e, rim=None):
    """Differentiate the intersection height at a fixed sensor column.

    Sliding the segment sideways contributes minus its slope times the
    horizontal displacement. Use both endpoint Jacobians in perspective.
    """
    c = e.camera
    q = c.project(p)
    u, v, _ = differential(c, q)
    bottom, valid = last(e.domain) if rim is None else rim
    x, y, idx, mix, gradient = envelope(q, len(bottom))
    keep = valid[x]
    x = x[keep]
    gap = (y[keep] - bottom[x]) / c.scale
    idx = idx[keep]
    slope = gradient[keep]
    jac = (v[idx] - slope[:, None, None] * u[idx]) * mix[keep, :, None] / c.scale
    return x, gap, idx, 1.0 / (1.0 + slope * slope), jac


def nearest(mask):
    """Index interior edge pixels for one-sided containment constraints."""
    edge = mask & ~cv2.erode(mask.astype("B"), np.ones((3, 3), "B")).astype(bool)
    y, x = np.nonzero(edge)
    return cKDTree(np.column_stack([x, y])) if len(x) else None


def escaped(points, e, tree):
    c = e.camera
    q = c.project(points)
    h, w = e.domain.shape
    x, y = np.rint(q[:, :2]).astype(int).T
    i = np.flatnonzero((x >= 0) & (x < w) & (y >= 0) & (y < h))
    i = i[~e.domain[y[i], x[i]]]
    d, idx = tree.query(q[i, :2])
    # A polygon through the corners of a sampled silhouette can lie
    # one pixel diagonal from the nearest occupied centre.
    valid = d > np.sqrt(2.0)
    i = i[valid]
    axis = (q[i, :2] - tree.data[idx[valid]]) / d[valid, None]
    u, v, _ = differential(c, q[i])
    jac = (axis[:, 0:1] * u + axis[:, 1:2] * v) / c.scale
    return i, (d[valid] - np.sqrt(2.0)) / c.scale, jac


def basis(p, center, order):
    radial = p - center
    radial[:, 1] = 0.0
    r = np.linalg.norm(radial, axis=1)
    if np.min(r) <= 0:
        raise ValueError("Attachment crosses its centre")
    direction = radial / r[:, None]
    level = np.broadcast_to([0.0, 1.0, 0.0], p.shape)
    field = modes(np.arctan2(direction[:, 2], direction[:, 0]), order)
    return (
        np.stack([level, direction], axis=-1)[:, :, :, None] * field[:, None, None, :]
    ).reshape(len(p), 3, -1)


def fit(
    ring,
    images,
    span,
    *,
    order=4,
    contain=1.0,
    height_prior=0.018,
    radius_prior=0.19,
    bend=0.075,
    sigma=0.092,
    steps=14,
    damping=0.62,
):
    """Estimate low frequency height and radial corrections in model units."""
    if (
        len(ring) < 3
        or min(order, span, sigma, height_prior, radius_prior, bend, steps) <= 0
        or not 0 < damping <= 1
        or contain < 0
    ):
        raise ValueError("Invalid terminal fit")
    sensors = []
    directions = []
    for e in images:
        c = e.camera
        rim = None
        if abs(c.R[2, 1]) <= 0.5 and c.R[1, 1] > 0.5:
            rim = last(e.domain)
            if rim[1].any():
                directions.append(c.R[2])
        sensors.append((e, rim, nearest(e.domain) if contain else None))
    if len(np.unique(np.round(directions, 6), axis=0)) < 3:
        raise ValueError("Insufficient independent viewing directions")
    edge = np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1)
    arc = (edge + np.roll(edge, 1)) / (2 * edge.sum())
    center = arc @ ring
    B = basis(ring, center, order)
    k = np.repeat(np.arange(order + 1), 2)[1:]
    reg = (bend * np.maximum(0.0, k * k - 1)) ** 2
    reg = np.r_[reg + height_prior, reg + radius_prior]
    coef = np.zeros(len(reg))
    views = {}
    for step in range(steps + 1):
        H = np.diag(reg)
        rhs = -coef * reg
        p = ring + B @ coef
        for e, rim, tree in sensors:
            rows = views.setdefault(e.name, [])
            row = {}
            if rim is not None:
                x, d, ix, w, jac = row_terms(p, e, rim)
                if len(x):
                    tol = 0.5 / e.camera.scale
                    valid = np.abs(d) > tol + span * 1.0e-7
                    row.update(
                        columns=len(x),
                        median=float(np.median(np.abs(d))),
                        outside=int((d > tol).sum()),
                        inside=int((d < -tol).sum()),
                    )
                    if valid.any():
                        a = np.einsum("ijk,ijkd->id", jac[valid], B[ix[valid]])
                        delta = d[valid]
                        weight = (
                            w[valid] / len(x) / np.hypot(1.0, delta / (span * sigma))
                        )
                        H += (a.T * weight) @ a
                        rhs -= a.T @ (weight * delta)
            if tree is not None:
                i, d, jac = escaped(p, e, tree)
                row["escaped"] = len(i)
                if len(i):
                    a = np.einsum("ij,ijd->id", jac, B[i])
                    weight = contain * arc[i] / np.hypot(1.0, d / (span * sigma))
                    H += (a.T * weight) @ a
                    rhs -= a.T @ (weight * d)
            rows.append(row)
        if step == steps:
            break
        update = np.linalg.solve(H, rhs)
        if np.max(abs(update)) < span * 1.0e-7:
            break
        coef += damping * update
    return (
        center,
        coef,
        dict(
            views={k: dict(before=s[0], after=s[-1]) for k, s in views.items()},
            iterations=step,
        ),
    )


def move(v, t, images, span, *, reach=1.0, order=4, **options):
    if reach <= 0:
        raise ValueError("Positive reach required")
    rim = loop(t, len(v))
    ring = v[rim].astype(float)
    center, coeff, stats = fit(ring, images, span, order=order, **options)
    dx = np.zeros_like(v)
    if coeff.any():
        distances = cKDTree(ring).query(v, distance_upper_bound=span * reach)[0]
        ids = np.flatnonzero(distances < span * reach)
        # Displace by the same smooth field throughout the supported band.
        weight = 1.0 - distances[ids] / (span * reach)
        weight = weight**2 * (3.0 - 2.0 * weight)
        dx[ids] = (basis(v[ids], center, order) @ coeff) * weight[:, None]
    stats.update(
        coefficients=coeff.tolist(), active=int(np.count_nonzero(np.any(dx, axis=1)))
    )
    return dx, stats
