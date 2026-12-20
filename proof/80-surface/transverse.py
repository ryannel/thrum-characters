"""Fit transverse projected widths by displacement on the original sensor rays."""

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from base import ramp
from raster import sample
from depth.section import raster_camera
from depth.shell.envelope import row_ends
from depth.shell.outline import constraints


def rays(cam, p):
    """One unit of camera depth, with projected x and y held fixed."""
    if not getattr(cam, "inverse_distance", 0.0):
        return np.broadcast_to(cam.R[2], p.shape)
    return cam.unproject(cam.project(p) + [0.0, 0.0, 1.0]) - p


def radial(p, q):
    return np.exp(-0.5 * cdist(p, q, "sqeuclidean"))


def knots(x, delta, w, pitch):
    """Preserve total arc length as sensor resolution or sampling density changes."""
    valid = (w > 1.0e-10) & np.isfinite(delta)
    if not valid.any():
        return x[:0], delta[:0], w[:0]
    x, delta, w = x[valid], delta[valid], w[valid]
    _, idx = np.unique(np.round(x / pitch).astype("i"), axis=0, return_inverse=True)
    total = np.bincount(idx, weights=w)

    def mean(value):
        return np.bincount(idx, weights=w * value) / total

    return np.column_stack([mean(c) for c in x.T]), mean(delta), total


def gradient(v, ref, p, dh, w, span, radii, ridge, *, cell=0.26, robust=0.029):
    # Displacements are solutions of a single robust problem over all
    # cameras. A smooth scalar field prevents the change from introducing
    # creases on the side surfaces or reversing the depth ordering.
    axes = ref.R.T / radii / span
    sample, value, mass = knots(p @ axes, dh / span, w, cell)
    if not len(value):
        return np.zeros_like(v)
    kernel = radial(sample, sample)
    estimate = np.zeros_like(value)
    for _ in range(3):
        penalty = ridge * np.hypot(1.0, (estimate - value) / robust) / mass
        coeff = solve(kernel + np.diag(penalty), value, assume_a="pos")
        estimate = kernel @ coeff
    result = np.empty(len(v))
    for k in range(0, len(v), 8192):
        chunk = v[k : k + 8192]
        result[k : k + len(chunk)] = radial(chunk @ axes, sample) @ coeff
    return rays(ref, v) * (span * result[:, None])


def refine(
    v,
    t,
    images,
    span,
    *,
    pitch=0.0044,
    radii=(0.46, 0.26, 0.38),
    limit=0.095,
    power=12.0,
    ridge=0.05,
    huber=0.08,
    vertical=0.0,
    margin=0.13,
    hold=0.22,
    range_gain=0.0,
    cell=0.26,
    robust=0.03,
):
    """Use the first image as the fixed parameterisation for common surfaces."""
    ref = images[0].camera
    eye, mask, _, measured, n, support, _ = constraints(images[0], pitch * span)
    first, _, depth = raster_camera(
        eye, np.float32(eye.project(v)), t, *mask.shape[::-1], exterior_only=True
    )
    rows = []
    report = {}
    for e in images[1:]:
        influence = (np.abs(e.camera.R[:2] @ ref.R[2]) ** power) * [1.0, vertical]
        if max(influence) < 1.0e-4:
            continue
        cam, domain, *_ = constraints(e, pitch * span)
        hit, bc, d = raster_camera(
            cam, np.float32(cam.project(v)), t, *domain.shape[::-1], exterior_only=True
        )
        for axis, weight in enumerate(influence):
            if weight < 1.0e-4:
                continue
            s, m = (hit.T >= 0, domain.T) if axis else (hit >= 0, domain)
            idx = np.flatnonzero(s.any(1) & m.any(1))
            if not len(idx):
                continue
            k = np.repeat(idx, 2)
            here = row_ends(s[idx]).ravel()
            target = row_ends(m[idx]).ravel()
            ok = (
                (here > 0)
                & (target > 0)
                & (here < s.shape[1] - 1)
                & (target < s.shape[1] - 1)
            )
            x, y = (k, here) if axis else (here, k)
            p = cam.unproject(np.column_stack([x, y, d[y, x]]))
            change = rays(ref, p)
            deriv = (cam.project(p + 0.001 * span * change)[:, axis] - here) / (
                0.001 * span
            )
            reliable = (np.abs(deriv) > 0.18 * cam.scale) & ok
            if not reliable.any():
                continue
            p = p[reliable]
            raw = (target[reliable] - here[reliable]) / deriv[reliable]
            # Each independent apparent width gets one vote, weighted by
            # information along the primary ray and measured source length.
            w = (
                e.gain
                * weight
                / (span * cam.scale * np.hypot(1.0, raw / (span * huber)))
            )
            f = eye.project(p)
            uv = np.float32(f[:, :2])
            seen = sample(np.float32(first >= 0), uv)
            delta = (
                sample(np.where(first >= 0, depth, 0.0), uv) / np.maximum(seen, 0.001)
                - f[:, 2]
            )
            w *= ramp(0.3, 0.98, seen) * ramp(margin, 0.04, np.abs(delta) / span)
            amount = span * limit * np.tanh(raw / (span * limit))
            rows.append((p, amount, w))
            report[e.name] = [
                float(weight),
                int(np.sum(w > 0)),
                np.percentile(raw, [5, 50, 95]).tolist(),
            ]
    if not rows:
        return np.zeros_like(v), report
    if hold:
        # Preserving a calibrated range is preferred to moving an entire
        # plane when only one line of it is known from a second projection.
        stride = max(1, int(round(0.145 * eye.scale * span)))
        y, x = np.mgrid[
            stride // 2 : mask.shape[0] : stride, stride // 2 : mask.shape[1] : stride
        ]
        use = (first[y, x] >= 0) & mask[y, x] & (support[y, x] > 0.8)
        x, y = x[use], y[use]
        p = eye.unproject(np.column_stack([x, y, depth[y, x]]))
        w = hold * (stride / (eye.scale * span)) ** 2 * np.maximum(n[y, x, 2], 0.0) ** 2
        w /= np.hypot(1.0, (depth[y, x] - measured[y, x]) / (0.05 * span))
        discrepancy = measured[y, x] - depth[y, x]
        expected = range_gain * span * limit * np.tanh(discrepancy / (span * limit))
        rows.append((p, expected, w))
    u = np.concatenate
    field = gradient(
        v,
        ref,
        *(u(x) for x in zip(*rows)),
        span,
        radii,
        ridge,
        cell=cell,
        robust=robust,
    )
    return field, report
