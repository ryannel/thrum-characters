"""Refine a single wall registration without moving any window by hand.

A shared projective correction over the entire view must improve agreement
with the repeating shop rhythm. A single foreground edge cannot explain it.
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .survey import HEIGHT, PPM, channels, prior


def pattern(image, coverage, pitch, course):
    """Likelihood of a common bay centre using opposite contrast at shop and home."""
    values = channels(image, coverage)
    columns = np.arange(image.shape[1], dtype=float) / PPM
    curves = []
    for level in range(3):
        _, sill, size, height = prior(level, pitch, course)
        a, b = [round((sill + t * height) * PPM) for t in (0.23, 0.82)]

        def profile(integral):
            return np.diff(integral[b] - integral[a]) / (b - a)

        gray, edge, _, valid, leaves = [profile(v) for v in values]
        keep = valid * (1 - leaves)
        paint = (1 - gray if level else gray) - 0.35
        mass = keep * (paint + 0.94 * edge)

        def smooth(v):
            return gaussian_filter1d(v, 0.094 * PPM)

        def at(v, x):
            return np.interp(x, columns, v, left=0, right=0)

        def mean(v, d, e):
            integral = np.r_[0, np.cumsum(v)] / PPM
            xx = np.arange(len(integral)) / PPM
            return (
                np.interp(columns + e, xx, integral)
                - np.interp(columns + d, xx, integral)
            ) / (e - d)

        detail = smooth(edge * keep)
        radius = size * 0.5
        inside = mean(mass, -0.78 * radius, 0.78 * radius)
        sides = [
            mean(mass, -1.62 * radius, -1.16 * radius),
            mean(mass, 1.16 * radius, 1.62 * radius),
        ]
        likelihood = inside - 0.5 * (sides[0] + sides[1])
        likelihood += 0.19 * (
            at(detail, columns - radius) + at(detail, columns + radius)
        )
        contact = mean(keep, -radius, radius)
        curves.append(smooth(likelihood) * np.clip(contact, 0, 1))
    return np.array(curves)


def optimise(curves, pitch, count):
    # Adjust the two endpoints and the convergence. Bound the changes to
    # significantly less than a whole lot, even at the least visible end.
    span = count * pitch
    x = (np.arange(count) + 0.5) * pitch
    t = x / span
    xs = np.arange(curves.shape[1]) / PPM
    v = curves[0] * 0.85 + curves[1] + curves[2] * 0.67
    if count < 3:
        return 0.0, 0.0, 0.0, 0.0
    options = np.linspace(-0.344, 0.344, 21) * pitch
    start, end, bow = [
        x.ravel()[:, None] for x in np.meshgrid(options, options, options)
    ]
    q = 4 * bow / span
    u = (x + start * (1 - t) + end * t + q * x) / (1 + q * t)
    contrast = np.interp(u, xs, v).clip(-0.25, 1.15).mean(axis=1)
    penalty = 0.54 * (
        (start / pitch) ** 2 + (end / pitch) ** 2 + 1.6 * (bow / pitch) ** 2
    )
    score = contrast - penalty[:, 0]
    idx = np.argmax(score)
    gain = score[idx] - score[len(score) // 2]
    if gain < 0.019:
        return 0.0, 0.0, 0.0, 0.0
    return float(start[idx, 0]), float(end[idx, 0]), float(q[idx, 0]), float(gain)


def refine(record, pitch, course):
    n = record["range"][1] - record["range"][0]
    span = n * pitch
    support = np.hstack([c for _, c in record["views"]])
    image = record["pixels"]
    curves = pattern(image, support, pitch, course)
    left, right, q, gain = optimise(curves, pitch, n)
    record["registration"] = dict(
        ends=[round(left, 4), round(right, 4)], curve=round(q, 5), gain=round(gain, 4)
    )
    if not gain:
        return
    # Hold the marked fascia, retain average vertical scale at the centre.
    scale = 1 + q * 0.5
    R = np.array(
        [
            [1 + (right - left) / span + q, 0, left],
            [course * q / span, scale, course * (1 - scale)],
            [q / span, 0.0, 1.0],
        ]
    )
    S = np.array([[PPM, 0, 0], [0, -PPM, PPM * HEIGHT], [0, 0, 1]])
    warp = S @ np.linalg.inv(R) @ np.linalg.inv(S)
    frame = (image.shape[1], image.shape[0])
    corrected = cv2.warpPerspective(image, warp, frame)
    mask = cv2.warpPerspective(support, warp, frame, flags=cv2.INTER_NEAREST)
    record["original_projection"] = record["projection"]
    record["projection"] = (np.array(record["projection"]) @ R).tolist()
    record["pixels"] = corrected
    record["views"] = []
    for j in range(n):
        low, high = round(j * pitch * PPM), round((j + 1) * pitch * PPM)
        record["views"].append((corrected[:, low:high], mask[:, low:high]))
