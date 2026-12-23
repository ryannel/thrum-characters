"""Parametric clay eyeball with circular front loops and independently posed optical axis."""

import numpy as np
from base import unit, ramp
from conform import LID, mirror


def eye_position(v, side):
    ix = LID if side == "Left" else mirror()[LID]
    lid = v[ix]
    width = np.linalg.norm(lid[7] - lid[21])
    scale = np.clip(width / 0.0275, 0.91, 1.076)
    radius = np.array([0.0145, 0.01285, 0.01245]) * scale
    centre = 0.52 * lid[0] + 0.48 * lid[15]
    centre[0] = 0.49 * centre[0] + 0.51 * (lid[7, 0] + lid[21, 0]) * 0.5
    centre[1] += 0.00033
    interior = lid[[26, 27, 0, 1, 2, 13, 14, 15, 16, 17]]
    gap = 1.0 - (((interior[:, :2] - centre[:2]) / radius[:2]) ** 2).sum(1)
    centre[2] = (
        np.median(interior[:, 2] - radius[2] * np.sqrt(np.maximum(gap, 0.0))) - 0.00115
    )
    return centre, radius


def shell(radius, iris=0.00562, pupil=0.00212, n=80):
    """Ring topology with a shallow iris engraving, no projected colour or baked glints."""
    radius = np.asarray(radius)
    if pupil <= 0 or not pupil < iris or iris + 0.001 >= radius.min() or n < 16:
        raise ValueError("Check globe radii")
    angle = np.arange(n) * 2 * np.pi / n
    polar = np.column_stack([np.cos(angle), np.sin(angle)])
    rho = np.r_[
        np.linspace(pupil * 0.18, pupil, 4),
        np.linspace(pupil + 0.00013, iris - 0.0003, 11),
        iris - 0.00011,
        iris,
        iris + 0.00018,
        iris + 0.00047,
        iris + 0.0009,
    ]
    xy = rho[:, None, None] * polar
    z = np.sqrt(1.0 - ((xy / radius[:2]) ** 2).sum(2)) * radius[2]
    strength = ramp(iris + 0.0003, iris - 0.00016, rho)
    depression = 0.00022 * strength + 0.00027 * ramp(
        pupil + 0.0004, pupil - 0.00012, rho
    )
    z -= depression[:, None]
    front = np.dstack([xy, z]).reshape(-1, 3)
    a0 = np.arccos(z[-1] / radius[2])
    s = np.linspace(0, 1, 32)[1:-1, None]
    arc = a0 + s * (np.pi - a0)
    tail = unit(xy[-1] / radius[:2])
    far = np.dstack([tail * np.sin(arc)[:, :, None], np.cos(arc)]) * radius
    v = np.vstack(
        [
            [0.0, 0.0, radius[2] - depression[0]],
            front,
            far.reshape(-1, 3),
            [0.0, 0.0, -radius[2]],
        ]
    )
    a = np.arange(1, len(v) - 1)
    b = a + np.where(a % n == 0, 1 - n, 1)
    t = np.vstack(
        [
            np.c_[a[:n] * 0, a[:n], b[:n]],
            np.c_[a[:-n], a[:-n] + n, b[:-n]],
            np.c_[b[:-n], a[:-n] + n, b[:-n] + n],
            np.c_[a[-n:], np.full(n, len(v) - 1), b[-n:]],
        ]
    )
    mid = v[t].mean(1)
    d = np.linalg.norm(mid[:, :2], axis=1)
    mat = np.where((mid[:, 2] > 0) & (d < iris), np.where(d < pupil, 2, 1), 0)
    return v, t, mat
