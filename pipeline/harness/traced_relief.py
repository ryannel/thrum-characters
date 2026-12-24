"""Lift traced curves into the rest sculpt. Only positions and support come from evidence."""

import numpy as np
from base import triangles, normals, ramp, unit
from harness.surface import visible


def bell(x, centre, width):
    return np.exp(-0.5 * ((x - centre) / width) ** 2)


def neutral_profile(label, x, t, score):
    """Signed sculpt offset in mm for a unit adult eye aperture. Widths are an artistic prior."""
    end = ramp(0.0, 0.15, t) * ramp(1.0, 0.82, t)
    if label == "lid":
        rise = bell(t, 0.54, 0.42)
        return (
            end
            * rise
            * ramp(0.10, 0.74, score)
            * (
                -0.57 * bell(x, 0.04, 0.45)
                + 0.30 * bell(x, -1.45, 1.52)
                + 0.62 * bell(x, 2.38, 1.91)
            )
        )
    if label == "under":
        return (
            end
            * ramp(0.03, 0.46, score)
            * (
                -0.257 * bell(x, 0, 0.60)
                + 0.39 * bell(x, -2.16, 1.75)
                + 0.095 * bell(x, 1.56, 1.57)
            )
        )
    if label == "fold":
        signal = ramp(0.0, 0.32, score)
        dimple = bell(t, 0.706, 0.144)
        return (
            end
            * (0.16 + 0.84 * signal)
            * (
                -(0.24 + 0.25 * dimple) * bell(x, 0, 0.68)
                - 0.31 * bell(x, 0.25, 2.11)
                + 0.34 * bell(x, 3.8, 2.83)
            )
        )
    if label == "upper":
        return (
            end
            * ramp(0.08, 0.47, score)
            * (
                -0.16 * bell(x, -1.89, 1.17)
                + 0.53 * bell(x, 0.21, 0.97)
                + 0.97 * bell(x, 2.0, 2.36)
            )
        )
    if label == "lower":
        return (
            end
            * ramp(0.065, 0.245, score)
            * (
                0.31 * bell(x, -2.6, 2.45)
                + 0.31 * bell(x, -1.1, 1.16)
                - 0.48 * bell(x, 1.31, 1.59)
            )
        )
    raise KeyError(label)


def band(v, q, s, paths, scale, free, gain):
    n = normals(v, q)
    sensor, offset = s.fitted()
    R, xy, z, visible_weight = visible(
        sensor.view, sensor.cam, v + offset, n, triangles(q)
    )
    # Millimetres in a face-normalized observation. Scale the amplitude to the
    # actual camera and the angle of incidence.
    mm = 0.43 / scale
    measure = sensor.view.pitch * 1000.0 / sensor.cam[2]
    amp = np.clip((1.0 - z * sensor.cam[6]) * measure / mm, 0.66, 1.4)
    signal = np.zeros((len(v), 4))
    for k, line in paths.items():
        p = xy.copy()
        if k == "seam":
            continue
        side = 1 if k.startswith("Left") else -1
        if k in ("upper", "lower"):
            part = 1
            shape = k
            # Above and below the same contact line the projected skin has
            # different foreshortening. Preserve one common horizontal axis.
            d = p[:, 0] - np.median(line.xy[:, 0])
            p[:, 1] += (
                scale * (0.86 if k == "upper" else 3.34) * bell(d / scale, 0.0, 45.0)
            )
            sign = 1.0
        elif k.endswith("fold"):
            part = 2
            shape = "fold"
            sign = -side
        else:
            part = 0
            shape = "lid" if k.endswith("lid") else "under"
            if shape == "under":
                part = 3
            sign = side
        i, d, t, support = line.locate(p, 16.0 / mm)
        delta = neutral_profile(shape, d * mm * sign, t, support)
        signal[i, part] += delta
    legal = free * ramp(0.10, 0.93, visible_weight) * amp
    towards = unit(0.77 * n + 0.23 * R[2])
    return towards * (legal * (signal @ gain) * 0.001)[:, None], signal, legal
