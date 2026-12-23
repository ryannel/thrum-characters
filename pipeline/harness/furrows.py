"""Directional skin-fold hypotheses from local achromatic contrast. No albedo is returned."""

import cv2
import numpy as np
from base import ramp


def blur(a, scale):
    return cv2.GaussianBlur(a.astype("f"), (0, 0), max(0.4, scale))


def lines(rgb, mask, pitch, scales=(0.31, 0.53, 0.78), slope=0.52):
    """Estimate fine crease locations. Depths are an artistic prior in millimetres.

    pitch in millimetres per pixel. Suppress pigmentation, points and silhouettes.
    A pale or dark subject should give the same response for the same contrast.
    """
    if pitch <= 0:
        raise ValueError("Positive pitch required")
    rgb = np.log(np.maximum(17, rgb.astype("f")))
    value = rgb @ np.array([0.50, 0.36, 0.14], "f")
    uv = rgb[:, :, 0] - rgb[:, :, 1]
    soft = blur(value, 0.52)
    dist = cv2.distanceTransform(mask.astype("u1"), cv2.DIST_L2, 5) * pitch
    grid_y, grid_x = np.indices(value.shape, dtype="f")

    def fetch(img, x, y):
        return cv2.remap(
            img,
            grid_x + x,
            grid_y + y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    strongest = np.zeros_like(value)
    ridges = np.zeros_like(value)
    for radius in scales:
        sigma = float(radius / pitch)
        a = blur(soft, sigma)
        b = blur(soft, sigma * 2.35)
        # Second-directional derivative across the line and along the fold.
        yy = cv2.Sobel(a, cv2.CV_32F, 0, 2, scale=sigma**2 / 4)
        xx = cv2.Sobel(a, cv2.CV_32F, 2, 0, scale=sigma**2 / 4)
        xy = cv2.Sobel(a, cv2.CV_32F, 1, 1, scale=sigma**2 / 4)
        delta = np.sqrt((xx - yy) ** 2 + 4 * xy**2)
        low = 0.5 * (xx + yy - delta)
        high = 0.5 * (xx + yy + delta)
        chroma = abs(blur(uv, sigma) - blur(uv, sigma * 2.35))
        theta = 0.5 * np.arctan2(2 * xy, xx - yy)
        nx, ny = np.cos(theta) * sigma, np.sin(theta) * sigma
        left = fetch(a, 2.4 * nx, 2.4 * ny) - a
        right = fetch(a, -2.4 * nx, -2.4 * ny) - a
        symmetry = ramp(
            -0.45, 0.15, np.minimum(left, right) / (np.maximum(0.001, b - a))
        )

        # Repeated gradients need a common orientation within a disk.
        def diffusion(field):
            return blur(field, 2.75 * sigma)

        # Estimate orientation coherence from the structure tensor.
        gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=sigma / 8)
        gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=sigma / 8)
        coherence = np.sqrt(
            diffusion(gx * gx - gy * gy) ** 2 + 4 * diffusion(gx * gy) ** 2
        ) / (diffusion(gx * gx + gy * gy) + 1.0e-6)

        directed = ramp(1.05, 0.25, abs(low) / (np.maximum(high, 0) + 0.001))
        confidence = (
            ramp(0.0009, 0.0085, high)
            * directed
            * ramp(1.6 * radius, 3.8 * radius, dist)
            * ramp(0.025, 0.008, chroma)
            * ramp(0.001, 0.007, b - a)
            * symmetry
            * ramp(0.22, 0.62, coherence)
        )
        # Prefer persistent elongated troughs to isolated high-contrast pixels.
        response = blur(confidence, sigma * 0.65) * ramp(0.0, 0.004, b - a)
        dark = np.clip((b - a) * 32.0, 0, 1.24)
        crease = response * dark
        shape = blur(
            0.56 * crease
            + 0.22
            * (fetch(crease, -ny * 1.5, nx * 1.5) + fetch(crease, ny * 1.5, -nx * 1.5)),
            sigma * 0.56,
        )
        strongest = np.maximum(strongest, np.minimum(0.54, radius * slope * shape))
        ridges = np.maximum(ridges, blur(shape, sigma * 2) * radius * slope * 0.44)
    return (ridges - strongest) * ramp(0.0, 0.6, dist)


def gradient_energy(d, pitch):
    dx = cv2.Sobel(d, cv2.CV_32F, 1, 0, scale=1.0 / (8 * pitch))
    dy = cv2.Sobel(d, cv2.CV_32F, 0, 1, scale=1.0 / (8 * pitch))
    return np.sqrt(dx * dx + dy * dy)
