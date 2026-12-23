"""Bound swing in bind-head space against multiple measured skin positions."""

from hair_segments import Surface
from hair_fibres import interior
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from base import unit, ramp
import numpy as np


def contacts(s, p):
    left, right = p[:, :, 0], p[:, :, 1]
    across = s.test(left, right)[0] >= 0
    sides = (s.test(p[:, :-1], p[:, 1:])[0] >= 0).any(2)
    diagonal = s.test(left[:, :-1], right[:, 1:])[0] >= 0
    other = s.test(right[:, :-1], left[:, 1:])[0] >= 0
    return across[:, :-1] | across[:, 1:] | sides | diagonal | other | interior(s, p)


def relax(data, a, g, drives):
    from fit import outward

    # Fit across a chair bend, opposite steps and a speaking smile. Probe
    # the signed sway extremes separately to reserve movement for a gust.
    p = a["pos"]
    center = g["center"]
    q = p.mean(axis=2)
    arc = np.cumsum(
        np.c_[np.zeros(len(q)), np.linalg.norm(np.diff(q, axis=1), axis=2)], 1
    )
    incident = outward(q, center)
    direct = ramp(4, 16, arc[..., None])
    normal = unit(incident * direct + (1 - direct) * g["normal"][:, None])
    surfaces = []
    for i in range(len(data["times"])):
        skin = data["skin"][i]
        coat = data["coat"][i]
        move = (skin[g["faces"]] * g["bary"][..., None]).sum(1) - g["points"][:, 0]
        drive = drives["Approach"][round(60 * data["times"][i])]
        surfaces.append(
            (move, Surface(skin, data["f"]), Surface(coat, data["g"]), drive)
        )
    active = np.arange(len(p))
    counts = []
    for attempt in range(16):
        base = p[active]
        follow = a["falloff"][active]
        head = np.zeros_like(follow, dtype=bool)
        jacket = np.zeros_like(head)
        sm = a["SwayA"][active]
        lg = a["LagA"][active]
        for j, (delta, skin, cloth, drive) in enumerate(surfaces):
            rest = base + delta[active, None, None, :] * follow[:, :, None, None]
            settings = [drive]
            if j in (0, 4, 9, 14, 17):
                settings.extend([(-1, 1), (1, -1), (-1, -1), (1, 1)])
            for dx, dz in settings:
                posed = rest + sm * dx + lg * dz
                for collision, surf in [(head, skin), (jacket, cloth)]:
                    hit = contacts(surf, posed)
                    if surf is skin:
                        # Allow for local neck rotation, expression and the
                        # separate root mesh. Preserve a clear exit chord.
                        inset = 0.10 + 0.72 * ramp(0, 7, arc[active])
                        hit |= contacts(
                            surf,
                            posed
                            - normal[active, :, None, :] * inset[:, :, None, None],
                        )
                    collision[:, :-1] |= hit
                    collision[:, 1:] |= hit
        bad = head | jacket
        counts.append([int(head.any(1).sum()), int(jacket.any(1).sum())])
        if not bad.any():
            break
        if attempt == 15:
            raise ValueError(f"Groom clearance failed after 16 passes: {counts}")
        q = base.mean(2)
        half = (base[:, :, 1] - base[:, :, 0]) * 0.5
        enlarge = lambda x: gaussian_filter1d(
            maximum_filter1d(x.astype(float), 3, axis=1), 0.85, axis=1, mode="nearest"
        )
        fade = enlarge(bad)
        radial = normal[active]
        disp = radial * enlarge(head)[..., None] * (1.45 + 0.31 * attempt)
        # A tip can enter the shoulder laterally from the open neck.
        # Raising only the intersected chord pushes the intersection
        # farther along the tail. Carry the entire free end with it.
        lift = enlarge(jacket)
        if attempt >= 4:
            lift = np.maximum.accumulate(lift, axis=1)
            disp += lift[..., None] * radial * 1.5
        disp[:, :, 1] += lift * (2.1 if attempt < 4 else 3.9)
        disp[:, 0] = 0
        q += disp
        half *= 1 - 0.36 * fade[..., None]
        p[active] = np.stack((q - half, q + half), 2)
        for tag in ["SwayA", "SwayB", "LagA", "LagB"]:
            a[tag][active] *= 1 - 0.58 * fade[:, :, None, None]
        active = active[bad.any(1)]
    return counts
