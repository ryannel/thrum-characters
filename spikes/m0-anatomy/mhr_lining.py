"""Surface returns for the open lip and lid rims. All positions are in mm."""

import numpy as np


def ocular(rim, angle, centre):
    """Continue the conjunctival surface over, then behind, a 24 mm globe."""
    local = rim - centre
    ca = np.cos(angle)
    sa = np.sin(angle)
    rim2 = local.copy()
    outer = np.maximum(0, ca * np.sign(centre[0])) ** 6
    rim2[:, 2] += 0.35 * sa - 0.55 * outer - 0.20 * ca**6
    rim2[:, 1] += 0.54 + 0.38 * ca**4
    rim2[:, 0] -= 0.85 * ca**5
    belt = np.stack((15 * ca, 1.2 + ca**4, 15 * sa), axis=1)
    rows = np.stack([rim2 * (1 - t) + belt * t for t in (0.0, 0.20, 0.40, 0.60, 0.80, 1.0)])
    r = np.linalg.norm(rows, axis=2, keepdims=True)
    rows *= np.maximum(1.0, 12.72 / r)
    return (
        np.concatenate(
            [rows, (belt * [0.9, 1, 0.9] + [0, 8, 0])[None], (belt * [0.4, 1, 0.4] + [0, 14, 0])[None]]
        )
        + centre
    )


def oral(rim, angle, wet, lower, ff, rest=None, oo=0.0):
    """Return lips into a jaw-aware oral bag. The perimeter at the back is
    recessed behind the CC0 gum shoulders and the mobile tongue root.
    """
    s, c = np.sin(angle), np.cos(angle)

    def row(x, y, z):
        return np.stack((x, y * np.ones_like(s), z), axis=1) + wet

    t = np.abs(s)
    a = np.sign(c) * abs(c) ** 0.72
    b = np.sign(s) * t**0.68
    side = abs(a)
    w = (0.5 - 0.85 * s).clip(0, 1)

    def attach(v):
        R, q = lower
        return v + w[:, None] * (v @ R.T + q - v)

    # Vestibular apex is in front of the gums, not at the back of the throat.
    anchor = attach(row(26.5 * a, 6.65 + 18.5 * side**2.25 - 1.6 * b, 18 * b - 1.2 * side**4))
    back = attach(row(35 * a, 13 + 16 * side**2, 27 * b))
    outer = attach(row(37 * a, 43, 29 * b))
    throat = attach(row(37 * a, 91, 29 * b))
    end = attach(row(28 * a, 101, 21 * b))
    if rest is not None:
        # Let the vestibular side walls follow lip spread and pucker.
        d = rim - attach(rest)
        narrow = max(ff, 1.0 - (1.0 - oo) ** 2)
        d *= (1.0 - narrow + narrow * side**3)[:, None]
        # During AA to OO the lip can retract laterally while the premolar
        # arch is still close. Let the cheeks glide over the rigid sockets.
        d[:, 0] *= 1.0 - 3.2 * oo * (1.0 - oo)
        # Bound posterior drift before the upper wall reaches the crowns.
        d[:, 1] = np.minimum(d[:, 1], 1.0 + 4.0 * np.clip(1.0 - s * 3.0, 0.0, 1.0))
        anchor += (1.30 - 0.50 * narrow) * d
        # Reserve a quarter millimetre of central vestibular space while
        # the lower lip rolls over the ridge into labiodental contact.
        anchor[:, 1] -= ff * (1 - ff) * np.maximum(0, -s) ** 5
        back += (1.0 - 0.50 * narrow) * d
        outer += 0.14 * d
    return np.stack((0.64 * rim + 0.36 * anchor, anchor, back, outer, throat, end)), w
