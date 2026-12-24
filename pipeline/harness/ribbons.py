"""Extract long connected crease observations with subpixel centre lines.

Allow interrupted evidence along a gently turning line. Never turn an isolated
dark mark, a truncation, or a colour edge directly into a 3D depression.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
import cv2
from base import unit, ramp
from harness.furrows import blur
from harness.traces import Trace
from harness.surface import dot


def ridge_maps(rgb, support, pitch, scales, early_clip=False):
    if not np.isfinite(pitch) or pitch <= 0 or not scales or min(scales) <= 0:
        raise ValueError("Check millimetres per pixel and feature radii")
    pitch = float(pitch)
    intensity = np.log(np.maximum(14, rgb.astype("f")))
    y = intensity @ np.array([0.50, 0.36, 0.14], "f")
    tint = intensity[:, :, 0] - intensity[:, :, 1]
    strength = np.zeros_like(y)
    dx = np.zeros_like(y)
    dy = np.zeros_like(y)
    scale = np.zeros_like(y)
    dist = cv2.distanceTransform(support.astype("u1"), cv2.DIST_L2, 5) * pitch
    yy, xx = np.indices(y.shape, dtype="f")

    def fetch(a, u, v):
        return cv2.remap(
            a, xx + u, yy + v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    for radius in scales:
        sigma = max(0.78, float(radius) / pitch)
        img = blur(y, sigma)

        def hessian(i, j):
            return cv2.Sobel(img, cv2.CV_32F, i, j, scale=sigma**2 / 4)

        a, b, c = hessian(2, 0), hessian(0, 2), hessian(1, 1)
        angle = 0.5 * np.arctan2(2 * c, a - b)
        nx, ny = np.cos(angle), np.sin(angle)
        d = np.hypot(a - b, 2 * c)
        high = (a + b + d) * 0.5
        low = (a + b - d) * 0.5
        lx, ly = 2.3 * sigma * nx, 2.3 * sigma * ny
        ahead = fetch(img, lx, ly) - img
        r = fetch(img, -lx, -ly) - img
        chroma = abs(blur(tint, sigma) - blur(tint, sigma * 2.7))
        support_score = (
            ramp(0.0004, 0.005, high)
            * ramp(1.05, 0.34, abs(low) / (np.maximum(high, 0) + 0.0001))
            * ramp(-0.007, 0.004, np.minimum(ahead, r))
            * ramp(0.035, 0.008, chroma)
            * ramp(2 + radius * 2.5, 6 + radius * 3, dist)
        )
        # Clipping before localization produces flat-topped ridges. Their
        # asymmetric non-maximum suppression breaks even a single smooth arc.
        contrast = np.maximum((ahead + r) * 0.5 + 0.25 * high, 0.0)
        if early_clip:
            contrast = np.minimum(contrast, 0.04)
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, scale=sigma / 8)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, scale=sigma / 8)
        blur_size = 4.2 * sigma
        mag = blur(gx * gx + gy * gy, blur_size)
        a0 = blur(gx * gx - gy * gy, blur_size)
        a1 = 2 * blur(gx * gy, blur_size)
        aligned = ((nx * nx - ny * ny) * a0 + 2 * nx * ny * a1) / (mag + 1e-6)
        value = contrast * support_score * ramp(0.28, 0.69, aligned)
        response = value.copy()
        for step in (1.3, 2.7, 4.0):
            add = fetch(value, ny * sigma * step, -nx * sigma * step) + fetch(
                value, -ny * sigma * step, nx * sigma * step
            )
            response += add
        value = 0.38 * value + 0.62 * (response / 7)
        use = value > strength
        dx[use] = nx[use]
        dy[use] = ny[use]
        scale[use] = radius
        strength[use] = value[use]
    before = fetch(strength, -dx, -dy)
    after = fetch(strength, dx, dy)
    peak = (strength >= before) & (strength > after) & (strength > 0.00115)
    d = 0.5 * (after - before) / np.maximum(1e-8, 2 * strength - before - after)
    pts = np.stack([xx[peak] + dx[peak] * d[peak], yy[peak] + dy[peak] * d[peak]], 1)
    tangents = np.stack([dy[peak], -dx[peak]], 1)
    return pts, tangents, np.minimum(strength[peak], 0.04), scale[peak]


def follow(pos, tangent, strength, width, pitch, bridge, minimum, threshold):
    """Match the two half-edges of each ridge point, then retain long arcs."""
    if len(pos) < 4:
        return []
    p = pos * pitch
    i, j = cKDTree(p).query_pairs(bridge, output_type="ndarray").T
    diff = p[j] - p[i]
    r = np.linalg.norm(diff, axis=1)
    u = unit(diff)
    ca = dot(tangent[i], u)
    cb = dot(tangent[j], u)
    c = np.abs(dot(tangent[i], tangent[j]))
    error = 2 - abs(ca) - abs(cb)
    compatible = (c > 0.78) & (error < 0.28) & (r > 0.25 * pitch)
    i, j, ca, cb, r, c, error = [a[compatible] for a in (i, j, ca, cb, r, c, error)]
    cost = (
        r * (1 + 5 * error + 2 * (1 - c))
        + 0.75 * error
        + 0.21 * (1 - c)
        + 0.04 * abs(width[i] - width[j])
    )
    cost = cost + 0.07 * (1 - ramp(0.002, 0.021, np.minimum(strength[i], strength[j])))
    # Resolve each half-edge once. Mutual nearest neighbours fragment the
    # strongest lines at subpixel phase changes. Unclaimed ends can still join.
    one = 2 * i + (ca >= 0)
    other = 2 * j + (cb < 0)
    chosen = np.full(2 * len(p), -1, dtype=int)
    for k in np.argsort(cost, kind="stable"):
        a0 = one[k]
        b0 = other[k]
        if chosen[a0] == -1 and chosen[b0] == -1:
            chosen[a0] = b0
            chosen[b0] = a0
    visited = np.zeros(len(p), dtype=bool)
    curves = []
    start = np.where((chosen < 0) & (chosen[np.arange(len(chosen)) ^ 1] >= 0))[0]
    for head in start:
        node = head
        chain = []
        while node != -1 and not visited[node // 2]:
            visited[node // 2] = True
            chain.append(node // 2)
            node = chosen[node ^ 1]
        if len(chain) < 6:
            continue
        x = p[chain]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
        if (
            length[-1] < minimum
            or length[-1] > len(chain) * 0.95
            or np.linalg.norm(x[0] - x[-1]) < 0.57 * length[-1]
        ):
            continue
        confidence = strength[chain]
        if np.percentile(confidence, 60) < threshold:
            continue
        distance = np.linspace(0, length[-1], 1 + int(np.ceil(length[-1] / 0.18)))
        xy = np.column_stack([np.interp(distance, length, col) for col in x.T])
        smooth = gaussian_filter1d(xy, 3.8, axis=0, mode="nearest")
        quality = gaussian_filter1d(np.interp(distance, length, confidence), 6.0)
        curves.append((Trace(smooth / pitch, quality), float(np.median(width[chain]))))
    return sorted(curves, key=lambda row: -len(row[0].xy))


def contours(
    rgb,
    support,
    pitch,
    scales=(0.29, 0.49, 0.78),
    bridge=1.84,
    minimum=8.0,
    threshold=0.006,
    early_clip=False,
):
    fragments = follow(
        *ridge_maps(rgb, support, pitch, scales, early_clip),
        pitch,
        bridge,
        min(3.2, minimum),
        threshold * 0.52,
    )
    return stitch(fragments, pitch, minimum, threshold)


def stitch(fragments, pitch, minimum, threshold):
    """Bridge only short gaps, with a tighter transverse than longitudinal limit."""
    if not fragments:
        return []
    x = np.array([t.xy[[0, -1]] for t, _ in fragments]).reshape(-1, 2) * pitch

    def step(t):
        return min(len(t.xy) - 1, 13)

    tang = unit(
        np.array(
            [t.xy[[0, -1]] - t.xy[[step(t), -step(t) - 1]] for t, _ in fragments]
        ).reshape(-1, 2)
    )
    a, b = cKDTree(x).query_pairs(4.0, output_type="ndarray").T
    diff = x[b] - x[a]
    r = np.linalg.norm(diff, axis=1)
    ca = dot(diff, tang[a])
    cb = -dot(diff, tang[b])
    c = -dot(tang[a], tang[b])
    er = np.sqrt(np.maximum(0, (r * r * 2 - ca * ca - cb * cb) * 0.5))
    valid = (
        (a // 2 != b // 2)
        & (ca > 0.72 * r)
        & (cb > 0.72 * r)
        & (c > 0.80)
        & (er < 0.36 + 0.14 * r)
    )
    cost = r + er * 3 + 5 * (1 - c)
    next_end = np.full(len(x), -1, dtype=int)
    for k in np.argsort(cost, kind="stable"):
        if not valid[k]:
            continue
        side = a[k]
        other = b[k]
        if next_end[side] < 0 and next_end[other] < 0:
            next_end[side] = other
            next_end[other] = side
    visited = set()
    out = []
    for end in np.where(next_end < 0)[0]:
        path = []
        widths = []
        while end >= 0 and end // 2 not in visited:
            trace, width = fragments[end // 2]
            k = 1 if end % 2 == 0 else -1
            path.append(np.column_stack([trace.xy, trace.support])[::k])
            widths.append(width)
            visited.add(end // 2)
            end = next_end[end ^ 1]
        if not path:
            continue
        chain = np.vstack(path)
        coords = chain[:, :2]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))] * pitch
        if (
            s[-1] < minimum
            or np.linalg.norm(coords[0] - coords[-1]) * pitch < 0.7 * s[-1]
            or np.percentile(chain[:, 2], 60) < threshold
        ):
            continue
        dist = np.linspace(0, s[-1], 1 + int(np.ceil(s[-1] / 0.18)))
        xy = np.column_stack([np.interp(dist, s, c) for c in coords.T])
        smooth = gaussian_filter1d(xy, 4.0, axis=0, mode="nearest")
        quality = gaussian_filter1d(np.interp(dist, s, chain[:, 2]), 5.0)
        out.append((Trace(smooth, quality), float(np.median(widths))))
    return sorted(out, key=lambda row: -len(row[0].xy))
