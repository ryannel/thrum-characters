"""Anatomical support and a bounded two-dimensional warp for reference relief."""

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from base import ramp
from harness.cranial import LIP, landmarks
from conform import islands, mirror
from lip_rings import BOOTH


def seam_points(v, s):
    ids = landmarks()
    p = s.raw(v)[:, :2]
    mp = s.marks[:, :2]
    use = ids[:, 2] < 3.2
    src = list(p[ids[use, 0].astype(int)])
    dst = list(mp[ids[use, 1].astype(int)])
    softness = list(ids[use, 2] * 3.0)
    for side in range(2):
        tags = BOOTH[side]
        # Match fractions along the upper lip and wet seam, avoiding changes
        # of parameter speed along the arch and a reference's closed aperture.
        corner = tags[2, 11]
        for indices, curve in [
            (tags[7, :12], mp[LIP[side][0]]),
            (tags[2, :12], 0.5 * (mp[LIP[side][2]] + mp[LIP[side][3]])),
            (tags[6, 19:10:-1], mp[LIP[side][1]]),
        ]:
            origin = p[indices[0]]
            scale = (curve[-1, 0] - curve[0, 0]) / (p[corner, 0] - origin[0])
            u = p[indices[2:-2:2]]
            x = curve[0, 0] + (u[:, 0] - origin[0]) * scale
            direction = np.argsort(curve[:, 0])
            y = np.interp(x, curve[direction, 0], curve[direction, 1])
            src.extend(u)
            dst.extend(np.c_[x, y])
            softness.extend([6.0] * len(u))
    return np.array(src), np.array(dst), np.array(softness)


class Register:
    def __init__(self, v, s):
        x, y, sigma = seam_points(v, s)
        self.rbf = RBFInterpolator(x, y - x, smoothing=sigma**2, degree=1)
        self.unit = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1).max()
        self.x = x
        self.kd = cKDTree(x)

    def __call__(self, p):
        w = ramp(0.36, 0.055, self.kd.query(p)[0] / self.unit)
        return p + self.rbf(p) * w[:, None]


def guides(v, eye):
    q, tex, tag = islands()
    free = np.zeros(len(v))
    free[q[tag == 0]] = 1.0
    free[q[np.isin(tag, [1, 3, 6])]] = 0.0
    # These are topology rows. No per-person vertex selections.
    for side in ["Left", "Right"]:
        a = eye[side + "rings"]
        free[a[:5]] = 0.0
        free[a[5:8]] = ramp(4.5, 7.8, np.arange(5, 8))[:, None]
    for b in BOOTH:
        free[b[:3]] = 0.0
        free[b[3]] = 0.04
        free[b[4]] = 0.55
    return free


def shield(v, eyes, scale=1.0):
    # A displacement whose footprint is broader than the remaining skin
    # thickness can touch the globe after a blink. Taper around the socket.
    aperture = np.ones(len(v))
    for k in ["Left", "Right"]:
        c, r = eyes[k]
        gap = (np.linalg.norm((v - c) / r, axis=1) - 1.0) * np.min(r)
        aperture = np.minimum(aperture, ramp(0.00035 * scale, 0.0028 * scale, gap))
    mid = 0.5 * (v[317] + v[294])
    wing = np.array([v[7086], v[mirror()[7086]]])
    entry = 0.38 * mid + 0.62 * wing
    distance = cKDTree(entry).query(v)[0]
    corners = [b[2, 11] for b in BOOTH]
    side = cKDTree(v[corners]).query(v)[0]
    return aperture * ramp(0.0055, 0.010, distance) * ramp(0.004, 0.009, side)
