"""Visible oral window and opposing wet margins of a rounded vowel.

Measure the dark central opening on the registered image. The terminal points
of a landmark curve describe the width of the mouth, not necessarily the
width admitting a ray into the oral cavity.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from base import ramp
from harness.stage import apply, invert


@dataclass(frozen=True)
class Window:
    width: float
    height: float
    center: tuple
    relative: float
    contrast: float


def dark_opening(rgb, warp, marks, pitch, step=0.115):
    if (
        marks.shape != (478, 2)
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or not np.isfinite(marks).all()
        or not (pitch > 0 and step > 0)
    ):
        raise ValueError("Invalid oral observation")
    origin = marks[[13, 14]].mean(0)
    width = np.linalg.norm(marks[61] - marks[291]) * pitch
    gap = (marks[14, 1] - marks[13, 1]) * pitch
    if not (16.0 < width < 96.0 and 1.0 < gap < 0.36 * width):
        return None
    x = np.arange(-width * 0.49, width * 0.49, step)
    y = np.arange(-width * 0.27, width * 0.27, step)
    grid = np.stack(np.meshgrid(x, y), 2)
    px = apply(invert(warp), origin + grid.reshape(-1, 2) / pitch).reshape(grid.shape)
    if np.any((px < 0) | (px >= np.array(rgb.shape[1::-1]) - 1)):
        return None
    # Red remains strong over vermilion and exposed enamel. Reject cases
    # without a distinct central void, including a tongue or tooth there.
    red = cv2.remap(rgb[:, :, 0], px.astype("f"), None, cv2.INTER_LINEAR).astype(float)
    ring = np.abs(y[:, None]) > 0.72 * gap
    mid = np.abs(x) < 0.1 * width
    core = red[np.ix_(abs(y) < 0.17 * gap, mid)]
    dark, high = np.median(core), np.median(red[ring & (abs(x) < 0.29 * width)])
    if high < 26 or dark > 0.4 * high:
        return None
    cut = (red < dark + 0.29 * (high - dark)).astype("u1")
    _, labels, boxes, means = cv2.connectedComponentsWithStats(cut)
    n = labels[np.argmin(abs(y)), np.argmin(abs(x))]
    if not n:
        return None
    a, b, w, h, pixels = boxes[n]
    if (
        a * b == 0
        or a + w == len(x)
        or b + h == len(y)
        or pixels < 0.38 * w * h
        or w * step > 0.72 * width
        or h * step < 0.34 * gap
        or h * step > 2.65 * gap
    ):
        return None
    return Window(
        float(w * step),
        float(h * step),
        tuple((means[n] * step + [x[0], y[0]]).tolist()),
        float(w * step / width),
        float((high - dark) / high),
    )


def spread(p, goal):
    from lip_rings import patch

    _, ids, _, weights, A = patch()
    shift = np.zeros_like(p)
    shift[ids] = A.solve(weights[:, None] * (goal[ids] - p[ids]))
    return shift


def rounded(p, window, scale=1.0, lift=1.0):
    """Couple both sides of the fissure and move the inner lining with the roll.

    All columns meet a shared contact curve. Interpolate by distance across
    the lips because the two cage strips have different vertex densities.
    """
    from lip_rings import BOOTH

    targets = p.copy()
    top, bottom = BOOTH[0][:, 0], BOOTH[0][:, 19]
    mid = p[[top[2], bottom[2]]].mean(0)
    half = window.width * 0.48
    gap = window.height * 0.93
    upper, lower = p[top[:8], 2].max(), p[bottom[:8], 2].max()
    # Advance the turned lower margin towards the upper roll. Taper through
    # the chin. A single frontal camera cannot recover depth at the seam.
    push = np.clip(upper - lower - 1.6, 0.0, 6.0) * lift
    reach = np.clip((p[top[2], 2] - p[bottom[2], 2]) * 0.25, -0.6, 1.3)
    for sign, ix in zip((-1, 1), BOOTH):
        a = p[ix].copy()
        span = abs(a[2, 12, 0] - mid[0])
        if not (span > half and half > 1 and 0 < gap < 10):
            raise ValueError("Check opening against lip width")
        for up, j in [(True, slice(0, 12)), (False, slice(19, 12, -1))]:
            x = abs(a[:, j, 0] - mid[0])
            tau = x / span
            central = ramp(1.015, 0.71, tau)
            arc = np.maximum(0.0, 1.0 - (x / half) ** 2) ** 0.64
            line = mid[1] + (a[2, 12, 1] - mid[1]) * np.minimum(1.0, tau) ** 2
            line += np.clip(-window.center[1], -1.0, 1.0) * 0.65 * ramp(0.93, 0.0, tau)
            # Wet margin, inner lining, dry roll. Keep the two contact rails
            # close while giving the external surface a convex cross-section.
            bend = np.array(
                [1.54, 0.48, 0.12, 0.43, 1.87, 3.8, 5.4, 6.8, 7.5, 8.0, 9.0]
            )[:, None]
            taper = np.array(
                [0.50, 0.93, 1.0, 1.0, 0.75, 0.41, 0.19, 0.04, 0.0, 0.0, 0.0]
            )[:, None]
            target = line + (1.0 if up else -1.0) * (0.5 * gap * arc + bend)
            a[:, j, 1] += taper * central * (target - a[:, j, 1])
            z = np.array(
                [0.69, 0.89, 1.0, 1.0, 0.88, 0.68, 0.42, 0.18, 0.04, 0.0, 0.0]
            )[:, None]
            extra = reach if up else push
            roundness = (1.0 if up else 1.46) * np.sin(
                np.minimum(1.0, tau) * np.pi
            ) ** 2
            a[:, j, 2] += z * central * (extra * ramp(1.0, 0.0, tau) + roundness)
        targets[ix] = a
    return spread(p, targets) * scale
