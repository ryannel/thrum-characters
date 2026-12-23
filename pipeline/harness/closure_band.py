"""Shape contact strips in the welded body, evaluated as Catmull-Clark surfaces."""

import numpy as np
from base import unit, ramp
from scipy.ndimage import gaussian_filter1d
from lip_rings import BOOTH
from harness.articulate import wet_line, ordered


def centerline(v, upper, lower):
    left = max(v[upper, 0].min(), v[lower, 0].min())
    right = min(v[upper, 0].max(), v[lower, 0].max())
    x = np.linspace(left, right, 151)
    yz = 0.5 * (ordered(v, upper, x) + ordered(v, lower, x))
    yz = gaussian_filter1d(yz, 2.4, axis=0)

    def sample(points):
        u = points[:, 0]
        horizontal = (u - 0.5 * (left + right)) / (right - left)
        y, z = [np.interp(u, x, a) for a in yz.T]
        return abs(horizontal), y, z

    return sample


def mouth(v, q, shift=0.68, roll=0.50, gap=0.17, ends=0.32):
    """Stagger two tapered wet lines to leave a glide plane at closure."""
    top, bottom = wet_line(len(v), q)
    sample = centerline(v, top, bottom)
    old = v.copy()
    for side in BOOTH:
        for j in range(5):
            for sign, sel in [(1, slice(0, 12)), (-1, slice(13, 20))]:
                run = side[j, sel]
                u, y, z = sample(old[run])
                w = ramp(0.485, ends, u)
                # The upper lip rolls forward over the opposing lower lip.
                rate = w * [0.26, 0.61, 1.0, 0.51, 0.15][j]
                v[run, 2] = old[run, 2] + sign * rate * shift * 0.001
                x = (v[run, 2] - z) * 1e3
                separation = 0.5 * gap + [1.1, 0.23, 0.0, 0.26, 1.3][j]
                value = y + 0.001 * (sign * separation - np.clip(x, -2.0, 2.0) * roll)
                use = w * [0.63, 0.93, 1.0, 0.85, 0.27][j]
                v[run, 1] = old[run, 1] + use * (value - old[run, 1])
    return v


def lids(
    v, q, shapes, charts, eyes, roll=0.53, shift=0.48, gap=0.13, layer=3, ends=0.29
):
    """Drape the upper lid over its partner with a tangential clearance."""
    for side, ring in charts.items():
        state = shapes["eyeBlink" + side]
        c, r = eyes[side]
        closed = v + state
        p = closed.copy()
        sample = centerline(p, ring[0, :14], ring[0, np.r_[0, 27:12:-1]])
        for i in range(layer + 1):
            for sign, span in ((1, slice(1, 13)), (-1, slice(14, 28))):
                run = ring[i, span]
                u, y, z = sample(p[run])
                fade = ramp(0.506, ends, u)
                add = (0.15, 0.84, 1.0, 0.78, 0.44, 0.17, 0.0)[i] * shift * fade
                closed[run, 2] += add * 0.001 * (1.0 if sign > 0 else -0.28)
                x = (closed[run, 2] - z) * 1e3
                baseline = (
                    y
                    + sign
                    * (gap * 0.5 + [0.0, 0.09, 0.21, 0.49, 0.95, 1.42, 2.4][i])
                    * 0.001
                )
                dest = baseline - np.clip(x, -0.78, 1.8) * 0.001 * roll
                retain = fade * [0.94, 0.97, 0.94, 0.79, 0.53, 0.27, 0.12][i]
                closed[run, 1] += retain * (dest - p[run, 1])
        state[:] = closed - v


def anchor(v, q, shapes, charts, eyes):
    """Let moving cheeks and nose carry the eyelids but leave the deep lining free."""
    from harness.socket import lining

    for side, ring in charts.items():
        center, r = eyes[side]
        back = lining(q, ring[0])
        distance = np.linalg.norm((v - center) / r, axis=1)
        available = ramp(0.99, 1.23, distance)
        available[back] = 0.0
        for key, d in shapes.items():
            if key.startswith("eyeBlink"):
                continue
            u = v - center
            normal = unit(u / r**2)
            into = np.minimum(0.0, np.sum(normal * d, axis=1))
            d -= normal * ((1.0 - available) * into)[:, None]
            d[back] *= ramp(0.0, 3.0, 3.0 - np.arange(len(back)))[:, None, None]
            if key.startswith(("eyeLook", "mouth", "cheek", "jaw")):
                d[ring[:5]] *= np.array([0.15, 0.30, 0.46, 0.74, 0.91])[:, None, None]


def ends(shapes, charts, a=0.435, b=0.515, g=0.6):
    for side, ring in charts.items():
        blink = shapes["eyeBlink" + side]
        u = np.arange(28)
        corner = np.minimum(u, 28 - u)
        gain = 1.0 - ramp(1.7, 4.8, corner)
        gain += g * (1.0 - ramp(1.5, 4.0, abs(u - 13)))
        scale = np.array([0.0, 0.31, 0.86, 1.0, 0.79, 0.44, 0.17, 0.025])
        arc = ring[:8, 1:13]
        push = (gain[None, 1:13] * scale[:, None])[:, :, None]
        blink[arc] += push * np.array([0.0, -a, b]) * 0.001


def finish(v, q, shapes, charts, eyes):
    """Fit narrow glide planes in the rest mouth and the paired blink targets."""
    from harness.articulate import refine_controls

    initial = v.copy()
    mouth(v, q, 0.50, 0.53, 0.19, 0.475)
    for name in ("mouthFunnel", "jawLeft", "jawRight", "jawForward"):
        shapes[name] += initial - v
    anchor(v, q, shapes, charts, eyes)
    lids(v, q, shapes, charts, eyes, 0.85, 0.42, 0.1, 4, 0.43)
    ends(shapes, charts)
    changes = refine_controls(v, q, shapes)
    return changes
