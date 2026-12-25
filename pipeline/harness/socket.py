"""Eyelid margin and lining constraints against an independently posed globe."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import dijkstra
from base import unit, ramp, triangles
from conform import islands, neighbor
from harness.surface import dot
from harness.cranial import projection_delta, EYE


def lining(q, edge):
    """Trace the concentric tubes inside either socket, preserving vertex order."""
    f, uv, tag = islands()
    if not np.array_equal(f, q):
        raise ValueError("Check body chart")
    mask = np.isin(tag, [3, 6])
    cells = f[mask]
    W = neighbor(int(q.max() + 1), cells)
    k = dijkstra(W, directed=False, unweighted=True, indices=edge, min_only=True)
    rings = [edge]
    while True:
        candidates = [W[i].indices for i in rings[-1]]
        options = [a[k[a] == len(rings)] for a in candidates]
        if not any(map(len, options)):
            break
        if not all(len(a) == 1 for a in options):
            raise ValueError("Broken orbit")
        rings.append(np.array(options, dtype=int)[:, 0])
    rows = np.stack(rings)
    if len(np.unique(rows)) != rows.size or len(rows) < 8:
        raise ValueError("Incomplete socket")
    return rows


def project_margin(v, rows, frame, left, amount=1.0):
    """Match the visible aperture to the front measurement across the entire rim."""
    sign = 1 if left else -1
    s, offset = frame.fitted()
    upper, lower, pupil = EYE[int(left)]
    basis = v[rows[2]]
    p = frame.raw(basis)[:, :2]
    targets = p.copy()
    for ids, samples in [(np.arange(14), upper), (np.arange(14, 28), lower)]:
        curve = frame.marks[samples, :2]
        targets[ids, 1] = np.interp(sign * p[ids, 0], sign * curve[:, 0], curve[:, 1])
    targets[[0, 13]] = frame.marks[[upper[0], upper[-1]], :2]
    delta = projection_delta(s.view, s.cam, basis + offset, targets)
    delta = gaussian_filter1d(delta, 0.72, axis=0, mode="wrap")
    d = np.arange(len(rows))
    blend = ramp(11, 3, d)[:, None, None]
    v[rows] += np.clip(delta, -0.00165, 0.00165)[None] * blend * amount


def triangle_nearest(x):
    """Nearest point of each 3D triangle to the origin, including degenerate edges."""
    a, b, c = x.transpose(1, 0, 2)
    u = b - a
    w = c - a
    h = dot(u, u)
    g = dot(u, w)
    j = dot(w, w)
    A = -dot(a, u)
    B = -dot(a, w)
    det = h * j - g * g
    denom = np.maximum(det, 1.0e-24)
    p = (A * j - B * g) / denom
    r = (B * h - A * g) / denom
    bary = np.stack([1.0 - p - r, p, r], axis=1)
    valid = (det > 1.0e-24) & (bary >= 0).all(1)
    t = np.roll(x, -1, axis=1) - x
    alpha = np.clip(-dot(t, x) / np.maximum(dot(t, t), 1.0e-24), 0.0, 1.0)
    near = x + t * alpha[..., None]
    edge = np.argmin(dot(near, near), axis=1)
    wts = np.eye(3)[edge]
    frac = alpha[np.arange(len(x)), edge, None]
    mix = wts * (1.0 - frac) + np.roll(wts, 1, axis=1) * frac
    bary[~valid] = mix[~valid]
    return np.einsum("ni,nij->nj", bary, x), bary


def stop(v, closed, q, center, radius, ring, lining, margin=0.00042, steps=11):
    """Fit the entire blink sweep against the optical shell's swept envelope.

    The lip of the lid travels forward over the cornea. Push it outward in
    depth, letting the hidden surface move radially around the equator.
    """
    W = neighbor(len(v), q)
    opening = np.zeros(len(v))
    opening[ring[:6]] = 1.0
    opening[lining[1]] = 0.14
    rr = radius + margin
    mask = np.linalg.norm(v - center, axis=1) < 0.022
    t = triangles(q)
    t = t[mask[t].any(1)]
    keys = np.unique(t)
    remap = np.searchsorted(keys, t)
    w = W[keys][:, keys]
    weight = opening[keys]
    x = v[keys] - center
    y = closed[keys] - center
    steps_taken = []
    for j in range(steps):
        push = np.zeros((len(x), 6))
        norm = np.zeros(len(x))
        contacts = 0
        for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
            p = (1 - frac) * x + frac * y
            a, b = triangle_nearest(p[remap] / rr)
            length = np.linalg.norm(a, axis=1)
            use = length < 0.999
            if not np.any(use):
                continue
            u = unit(a[use])
            gap = (1.0 - length[use]) * rr.min()
            tri = remap[use]
            contacts += len(tri)
            radial = unit(u / rr)
            dr = radial[:, None, :] + weight[tri, None] * ramp(
                0.3, 0.78, radial[:, 2, None, None]
            ) * ([0.0, 0.0, 1.0] - radial[:, None, :])
            pushvec = (
                dr
                * gap[:, None, None]
                / np.maximum(0.39, dot(dr, radial[:, None]))[..., None]
            )
            influence = b[use] * 0.5 + 0.5
            force = pushvec * influence[..., None] / (frac**2 + (1.0 - frac) ** 2)
            np.add.at(
                push, tri, np.concatenate([(1.0 - frac) * force, frac * force], axis=-1)
            )
            np.add.at(norm, tri, influence)
        steps_taken.append(contacts)
        if not contacts and j:
            break
        shift = push / np.maximum(norm[:, None], 0.1)
        for i in range(2):
            avg = w @ shift
            gap = np.linalg.norm(shift, axis=1)
            shift = np.where(
                (np.linalg.norm(avg, axis=1) * 0.84 > gap)[:, None], avg * 0.84, shift
            )
        x += shift[:, :3]
        y += shift[:, 3:]
        for points in [x, y]:
            indices = np.searchsorted(keys, ring[:5])
            patch = points[indices]
            length = np.linalg.norm(patch / rr, axis=2)
            for i, inc in enumerate([0.33, 0.32, 0.19, 0.09], 1):
                patch[i - 1]
                target = length[i - 1] + inc * 0.001 / rr.min()
                factor = ramp(0.1, 0.45, patch[i, :, 2] / rr[2])
                patch[i] *= (1.0 + factor * np.maximum(0, target / length[i] - 1.0))[
                    :, None
                ]
                length[i] = np.linalg.norm(patch[i] / rr, axis=1)
            points[indices] = patch
    v[keys] = x + center
    closed[keys] = y + center
    return steps_taken


def adapt(v, q, shapes, eyes, charts, frame, margin=0.38, amount=0.96, depth=1.0):
    """Pose-coupled rest and blink socket, in metric coordinates.

    If the input scaffold already provides the opening and globe centres,
    pass frame=None to apply the clearance solve without a new registration.
    """
    reports = {}
    for side, (c, r) in eyes.items():
        name = "eyeBlink" + side
        left = side == "Left"
        rows = charts[side]
        back = lining(q, rows[0])
        base = v.copy()
        closed = v + shapes[name]
        if frame is not None:
            project_margin(v, rows, frame, left, amount)
        scale = r[2] / 0.01245
        r[:] = np.array([0.01354, 0.01249, 0.01240]) * scale
        if frame is not None:
            pm = EYE[int(left)][2]
            s, off = frame.fitted()
            apex = c + [0, 0, r[2]]
            aim = projection_delta(
                s.view, s.cam, (apex + off)[None], frame.marks[[pm], :2]
            )[0]
            c[:2] += np.clip(aim[:2] * 0.63, -0.00128, 0.00128)
        c[2] -= 0.001 * depth
        # The upper and lower lid tips taper into a shared corner.
        u = np.arange(28)
        half = np.where(u < 13, 1.0, -1.0)
        fade = ramp(0, 2.0, np.minimum(np.minimum(u, 28 - u), abs(u - 13)))
        # Retain curved relief through the roll. Avoid a tall step between lid and globe.
        for k, pos in enumerate((v, closed)):
            a = pos[rows] - c
            for j in range(3):
                xy = a[j, :, :2] / r[:2]
                z = r[2] * np.sqrt(np.clip(1.0 - (xy**2).sum(1), 0.0, 1.0))
                tip = z + (0.00035, 0.00102, 0.00162)[j]
                t = ramp(0.001, 0.008, z)
                a[j, :, 2] += (tip - a[j, :, 2]) * t * [1.0, 0.72, 0.46][j]
            if k:
                a[0, :, 1] += 0.000072 * half * fade
            pos[rows] = a + c
        history = stop(v, closed, q, c, r, rows, back, margin * 0.001)
        shapes[name][:] = closed - v
        reports[side] = dict(
            penetration=history,
            maximum_change_mm=round(
                float(np.max(np.linalg.norm(v - base, axis=1)) * 1e3), 4
            ),
        )
    return reports
