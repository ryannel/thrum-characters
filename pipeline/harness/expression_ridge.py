"""Directional groove estimates in local material coordinates, lengths in mm.

Luminance is evidence for the track and the width. Relief is a bounded prior.
The sign of a crease is fixed. Illumination is never baked into the output.
"""

import cv2
import numpy as np
from base import ramp
from harness.furrows import blur
from harness.expression_lines import mapping, support


def layers(rgb, pitch):
    """Thin normalized ridges, long in one direction, and supported on both banks."""
    pitch = float(pitch)
    if (
        not np.isfinite(pitch)
        or pitch <= 0
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
        or not np.isfinite(rgb).all()
    ):
        raise ValueError("Check skin observation")
    y, x = np.indices(rgb.shape[:2], dtype="f")
    value = np.log(np.maximum(14.0, rgb.astype("f")))
    z = value @ np.float32([0.55, 0.32, 0.13])
    # Use local band contrast as a scale. A fixed dark-line threshold
    # privileges the shaded side of the face.
    fine = blur(z, 0.11 / pitch) - blur(z, 1.15 / pitch)
    scale = np.sqrt(np.maximum(0.0, blur(fine * fine, 2.1 / pitch)) + 0.012**2)
    for radius in (0.18, 0.285, 0.44, 0.68, 1.03):
        sigma = max(0.8, radius / pitch)
        v = blur(z, sigma)

        def hessian(i, j):
            return cv2.Sobel(v, cv2.CV_32F, i, j, scale=sigma * sigma / 4)

        xx, xy, yy = hessian(2, 0), hessian(1, 1), hessian(0, 2)
        aperture = np.hypot(xx - yy, 2 * xy)
        ridge = 0.5 * (xx + yy + aperture)
        parallel = 0.5 * (xx + yy - aperture)
        theta = 0.5 * np.arctan2(2 * xy, xx - yy)
        dx, dy = np.cos(theta), np.sin(theta)

        def shift(im, across=0, along=0):
            return cv2.remap(
                im,
                x + across * dx - along * dy,
                y + across * dy + along * dx,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        # Reject the concave side of a step edge and isolated dark spots.
        u = shift(v, 2.18 * sigma) - v
        w = shift(v, -2.18 * sigma) - v
        trough = np.minimum(u, w)
        elongation = ramp(0.95, 0.21, np.abs(parallel) / np.maximum(0.001, ridge))
        local = ramp(-0.44, 0.32, trough / np.maximum(0.001, ridge))
        d = (blur(v, 2.26 * sigma) - v) / scale
        power = ramp(0.12, 0.77, ridge / scale) * ramp(0.085, 0.65, d)
        mass = power * elongation * local
        # Coherence at two distances along the tangent suppresses speckle.
        cross = np.cos(2 * theta)
        skew = np.sin(2 * theta)
        t = np.zeros_like(z)
        for k in (-2.4, -1.2, 1.2, 2.4):
            h = k * max(sigma, 2.0)
            agree = (
                shift(mass * cross, along=h) * cross
                + shift(mass * skew, along=h) * skew
            )
            t += 0.25 * np.maximum(0, agree)
        coherence = ramp(0.075, 0.53, t)
        # Thin ridge support. Cross-section is constructed separately below.
        center = ramp(
            -0.18,
            0.14,
            1.0
            - np.maximum(shift(ridge, 0.84 * sigma), shift(ridge, -0.84 * sigma))
            / np.maximum(0.001, ridge),
        )
        signal = mass * coherence * center
        yield radius, signal, dx, dy


def troughs(neutral, posed, flow, pitch, gain=1.0, safety=0.45):
    # Both patches are in the same window. Sampling happens after detection.
    if (
        flow.shape != posed.shape[:2] + (2,)
        or neutral.shape != posed.shape
        or not 0 <= safety <= 1
    ):
        raise ValueError("Incompatible windows")

    def pull(x):
        return cv2.remap(
            x, flow, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    groove = np.zeros_like(posed[..., 0], dtype="f")
    evidence = groove.copy()
    for (r, observed, nx, ny), (_, known, *_) in zip(
        layers(posed, pitch), layers(neutral, pitch)
    ):
        radius = max(1, int(round(0.58 / pitch)))
        old = cv2.dilate(known, np.ones((radius * 2 + 1,) * 2, "u1"))
        strength = pull(observed) * (1.0 - safety * np.clip(old, 0.0, 1.0))
        # Avoid tiny triangular ridges when sampling fine maps on the mesh.
        # The same trough seen at several widths must not add several depths.
        k = max(0.29, 0.83 * r) / pitch
        smooth = blur(strength, k)
        groove = np.maximum(groove, (0.22 + 0.25 * r) * np.tanh(2.85 * smooth))
        evidence = np.maximum(evidence, strength)
    sculpt = blur(groove, 1.27 / pitch) - groove
    return (0.43 * np.tanh(sculpt * gain / 0.43)).astype("f"), evidence


def periocular(rest, posed, p, q, pitch, gain=1.0, safety=0.45):
    """Discover folds on either temple. The two sides never share a template."""
    h, w = posed.shape[:2]
    uv, jac = mapping(p, q, (w, h), pitch)
    dst = support(p, (w, h), pitch)
    src = support(q, (w, h), pitch)
    observed = cv2.remap(src, uv, None, cv2.INTER_LINEAR)
    coverage = np.minimum(dst, observed)
    output = np.zeros((h, w), "f")
    flags = output.copy()
    evidence = output.copy()
    if not np.isfinite(p).all() or rest.shape != posed.shape:
        raise ValueError("Different expression inputs")
    for idx, sgn in ((33, -1), (263, 1)):
        cx, cy = np.rint(p[idx]).astype(int)
        k = int(np.ceil(32 / pitch))
        y0, y1 = max(0, cy - k), min(h, cy + k)
        x0, x1 = max(0, cx - k), min(w, cx + k)
        if min(x1 - x0, y1 - y0) < k:
            raise ValueError("Cropped eye region")
        a = np.s_[y0:y1, x0:x1]
        y, x = np.indices((y1 - y0, x1 - x0), dtype="f")
        across = (x + x0 - p[idx, 0]) * pitch * sgn
        down = (y + y0 - p[idx, 1]) * pitch
        f = uv[a] - np.float32([x0, y0])
        value, signal = troughs(rest[a], posed[a], f, pitch, gain, safety)
        # Let the lower arc sweep underneath the eye. Spare the moving rim.
        zone = ramp(-6.0 - np.clip(down, 0, 9), -1.0 - np.clip(down, 0, 9), across)
        zone *= ramp(22.0, 14.0, np.hypot(across, (down - 2.0) * 1.14))
        zone *= ramp(0.02, 0.6, coverage[a]) * ramp(
            0.14, 0.51, blur(jac[a], 1.2 / pitch)
        )
        output[a] += value * zone
        evidence[a] += signal * zone
        flags[a] = np.maximum(flags[a], zone)
    return output, flags, evidence
