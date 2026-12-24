"""Material-space turn of the conjunctival lining over a fitted globe.

Move the original orbital rings rather than placing a disconnected patch.
An ellipsoidal arc keeps the vertex normalised radius constant. This is only
an initial proposal. Faces between ring samples and mixed poses need testing.
"""

import numpy as np
from harness.socket import lining


def roll(v, c, r, sign, angle):
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or r.shape != (3,)
        or not np.all(r > 0)
        or not np.isfinite(v).all()
        or not np.isfinite(angle).all()
        or abs(sign) != 1
    ):
        raise ValueError("Check globe or angle")
    a = (v - c) / r
    b = a.copy()
    b[:, 0] = np.cos(angle) * a[:, 0] + sign * np.sin(angle) * a[:, 2]
    b[:, 2] = np.cos(angle) * a[:, 2] - sign * np.sin(angle) * a[:, 0]
    return (b - a) * r


def turn(v, q, rows, c, r, sign, medial, lateral, margin):
    if rows.shape[1] != 28 or not all(0 <= g <= 2.0 for g in (medial, lateral, margin)):
        raise ValueError("Check rim convention and controls")
    inside = lining(q, rows[0])
    out = np.zeros_like(v)
    index = np.arange(28)
    inner = np.exp(-0.5 * (np.minimum(index, 28 - index) / 1.32) ** 2)
    outer = np.exp(-0.5 * ((index - 13) / 1.47) ** 2)
    for indices, gain in (
        (inside[3], 0.09),
        (inside[2], 0.33),
        (inside[1], 0.71),
        (rows[0], 1.0),
        (rows[1], 0.57),
        (rows[2], 0.21),
        (rows[3], 0.045),
    ):
        theta = gain * (0.226 * inner * medial - 0.141 * outer * lateral)
        out[indices] = roll(v[indices], c, r, sign, theta)
    # Give the dry margin a shallow round section. Keep the two opposing
    # directions separate and preserve the original contact at full blink.
    weight = (1 - inner) * (1 - outer)
    for indices, depth in ((rows[1], 0.07), (rows[2], 0.21), (rows[3], 0.08)):
        out[indices, 2] += depth * weight * margin * 0.001 * r[2] / 0.01245
    return out
