"""Front view estimates of pupil and iris radii from a registered portrait."""

import numpy as np
import cv2
from scipy.optimize import least_squares


def rays(rgb, center, pitch, radial, angles):
    if not pitch > 0 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Check scale and RGB input")
    direction = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    xy = center + direction[:, None, :] * radial[None, :, None] / pitch
    if not np.all((xy >= 0) & (xy < np.array(rgb.shape[1::-1]) - 1)):
        raise ValueError("Iris is outside the observation")
    return cv2.remap(
        rgb.astype("f", copy=False), xy.astype("f"), None, cv2.INTER_LINEAR
    )


def find(rgb, center, pitch, pupil=False):
    """Fit a robust circle to outward light steps along the exposed arcs."""
    if pupil:
        a, b, d, span, initial = 0.70, 2.77, 0.265, 1.30, 1.57
    else:
        a, b, d, span, initial = 4.52, 7.89, 0.36, 0.53, 6.12
    theta = np.linspace(-span, span, 63)
    theta = np.r_[theta, theta + np.pi]
    radii = np.arange(a, b, 0.055)
    sample = rays(rgb, center, pitch, radii, theta)
    value = sample @ np.array([0.31, 0.54, 0.15], "f")
    soft = cv2.GaussianBlur(value, (0, 0), 2.75, 0.95)
    n = round(d / 0.055)
    delta = soft[:, 2 * n :] - soft[:, : -2 * n]
    score = delta * radii[None, n:-n] ** -0.25
    i = score.argmax(1)
    weight = delta[np.arange(len(i)), i]
    active = weight > max(5, np.percentile(weight, 55) * 0.34)
    if active.sum() < 30 or min(active[:63].sum(), active[63:].sum()) < 9:
        raise ValueError("Insufficient independent limbus support")
    directions = np.stack([np.cos(theta), np.sin(theta)], -1)
    p = (directions * radii[i + n, None])[active]

    def residual(z):
        return np.r_[np.linalg.norm(p - z[:2], axis=1) - z[2], 0.42 * z[1], 0.13 * z[0]]

    fit = least_squares(
        residual,
        [0.0, 0.0, initial],
        loss="soft_l1",
        f_scale=0.135,
        bounds=([-1.38, -1.38, a], [1.38, 1.38, b]),
    )
    diameter = fit.x[2] * 2
    displacement = fit.x[:2]
    error = np.abs(fit.fun[:-2])
    if not fit.success or np.median(error) > 0.39:
        raise ValueError("Weak support for a circular boundary")
    return dict(
        radius_mm=float(diameter / 2.0),
        center=(center + displacement / pitch).tolist(),
        shift_mm=displacement.tolist(),
        median_mm=float(np.median(error)),
        rays=int(active.sum()),
        fraction=float(np.mean(error < 0.275)),
    )


def estimate(rgb, points, span_mm):
    if (
        points.shape != (478, 2)
        or not np.isfinite(points).all()
        or not np.isfinite(span_mm)
        or span_mm <= 0
    ):
        raise ValueError("Check measurements")
    distance = np.linalg.norm(points[468] - points[473])
    if distance < 110:
        raise ValueError("Insufficient eye resolution")
    pitch = span_mm / distance
    rows = {}
    for side, ix in (("Right", 468), ("Left", 473)):
        boundary = find(rgb, points[ix], pitch)
        core = find(rgb, np.array(boundary["center"]), pitch, True)
        rows[side] = dict(iris=boundary, pupil=core)
    return dict(pitch=pitch, eyes=rows)
