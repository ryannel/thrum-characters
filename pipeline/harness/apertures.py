"""Move the medial lining into a shallow canthal turn and refine the mouth as a volume."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from base import ramp
from harness.socket import lining
from lip_rings import BOOTH


def corner(v, q, rows, c, r, sign, strength=1.0, opening=0.0, closed=False):
    """Turn the first inner rows over a fitted globe. Return a three-axis rest displacement."""
    tube = lining(q, rows[0])
    out = np.zeros_like(v)
    u = np.arange(rows.shape[1])
    u = np.where(u > 14, u - 28, u)
    # Inner corner lies at parameter zero. Put the most medial roll just
    # inside the rim. Use the existing socket rather than attaching a disc.
    slope = np.exp(-0.5 * ((u + 0.05) / 1.69) ** 2)
    for indices, x, z in [
        (tube[2], 0.54, 0.74),
        (tube[1], 1.39, 1.58),
        (rows[0], 2.42, 2.52),
        (rows[1], 0.71, 0.89),
        (rows[2], 0.045, 0.24),
    ]:
        gain = strength * r[2] / 0.01245
        if closed:
            gain = 0.0
        out[indices] = slope[:, None] * np.array([sign * x, -0.025, z]) * (0.001 * gain)
    if opening and not closed:
        # Only the open shape changes. Retain the entire staggered seal at closure.
        halfway = np.where(u >= 0, u, 28 + u)
        phi = (
            np.where(halfway < 13, halfway / 13.0, 1.0 + (halfway - 13.0) / 15.0)
            * np.pi
        )
        gain = np.sin(phi)
        gain *= abs(gain) ** 0.59
        gain *= np.where(gain > 0, 1.08, 0.88)
        out[
            rows,
            :,
        ] += (
            np.array([0.0, opening * 0.001, 0.0])
            * gain[None, :, None]
            * ramp(10.0, 4.0, np.arange(len(rows)))[:, None, None]
        )
    active = np.linalg.norm(out, axis=1) > 1.0e-7
    a = v[active] + out[active] - c
    ref = v[active] - c
    # Preserve pre-existing safety margins where no change was requested.
    protect = np.minimum(np.linalg.norm(ref / r, axis=1), 1.061)
    size = np.linalg.norm(a / r, axis=1)
    a *= np.maximum(protect / size, 1.0)[:, None]
    out[active] = a - ref
    return out


class MouthWarp:
    def __init__(self, v, frame, line):
        ends = np.asarray([side[2, 11] for side in BOOTH])
        self.origin = np.mean(v[ends], axis=0)
        self.width = 0.5 * np.linalg.norm(v[ends[1]] - v[ends[0]])
        p = frame.raw(v[ends])
        want = frame.marks[[61, 291], :2]
        self.scale = np.clip(
            (want[1, 0] - want[0, 0]) / (p[1, 0] - p[0, 0]) - 1.0, -0.12, 0.17
        )
        self.tip = v[BOOTH[0][2, 0]].copy()
        # The signed groove is the local seam on the reference. Fit relative
        # curvature rather than its absolute camera translation.
        idx = np.r_[BOOTH[0][2, 11:0:-1], BOOTH[1][2, :12]]
        x = (v[idx, 0] - self.origin[0]) / self.width
        y = frame.raw(v[idx])[:, 1]
        d = frame.fitted()[0].view.pitch
        tt = np.linspace(-1.0, 1.0, 97)
        measured = np.interp(
            (tt + 1) * 0.5 * np.ptp(line.xy[:, 0]) + np.min(line.xy[:, 0]),
            line.xy[:, 0],
            line.xy[:, 1],
        )
        old = np.interp(tt, x, y)
        dh = gaussian_filter1d((old - measured) * d, 3.8)
        dh -= np.mean(dh)
        self.curve = CubicSpline(tt, np.clip(dh, -0.00165, 0.00165))

    def __call__(self, p, wide=1.0, bow=1.0, fullness=0.0):
        x, y, z = ((p - self.origin) / self.width).T
        u = np.abs(x)
        depth = ramp(-0.39, 0.00, z)
        side = ramp(1.86, 0.97, u)
        w = side * depth * ramp(0.96, 0.44, abs(y))
        offset = np.zeros_like(p)
        offset[:, 0] = self.scale * wide * x * self.width
        offset[:, 1] = (
            self.curve(np.clip(x, -1.0, 1.0)) * bow * np.exp(-0.5 * (y / 0.41) ** 2)
        )
        lip = np.exp(-0.5 * ((y + 0.125) / 0.269) ** 2)
        offset[:, 2] = fullness * 0.001 * lip * ramp(1.0, 0.62, u)
        return w[:, None] * offset
