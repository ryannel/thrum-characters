"""Rotate the wet lip margin about the fitted commissure-to-commissure arc.

XYZ in mm, Y up, Z anterior. A closure field is active over the measured
closed controls and falls away as the mouth opens. The in-between field is
separate so contact projection need not move either endpoint.
"""

from dataclasses import dataclass
import string
import numpy as np
from scipy.ndimage import gaussian_filter1d


def ease(start, stop, x):
    w = np.clip((x - start) / (stop - start), 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)


@dataclass(frozen=True)
class Release:
    limits: dict
    details: tuple
    rate: float = 2.8
    smooth: bool = False
    exponent: float = 1.0

    def __post_init__(self):
        if (
            not self.limits
            or not self.details
            or type(self.smooth) is not bool
            or not 1.0 <= self.exponent <= 3.0
            or (self.smooth and self.exponent != 1.0)
            or not 0.0 < self.rate <= 10.0
            or not all(0 <= x <= 1 for x in self.limits.values())
            or set(self.limits) & set(self.details)
            or len(set(self.details)) != len(self.details)
        ):
            raise ValueError("Check closed controls")

    @classmethod
    def from_actions(cls, controls, actions, rate=2.8, *, smooth=False, exponent=1.0):
        closed = [a["controls"] for a in actions.values() if a["sealed"]]
        if not closed:
            raise ValueError("Missing closed pose")
        limits = {
            k: max([0.0, *(q.get(k, 0.0) for q in closed)])
            for k in sorted(controls)
            if k.startswith(("jaw", "mouth"))
        }
        opens = []
        for k, r in actions.items():
            if r["sealed"]:
                continue
            u = "Detail " + k.title()
            if (
                r["controls"].get(u) != 1.0
                or u not in controls
                or any(
                    a["controls"].get(u, 0.0) != 0.0
                    for i, a in actions.items()
                    if i != k
                )
            ):
                raise ValueError("Missing exclusive expression key " + k)
            opens.append(u)
        return cls(limits, tuple(sorted(opens)), rate, smooth, exponent)

    def weights(self, state):
        if not all(np.isfinite(v) for v in state.values()):
            raise ValueError("Nonfinite controls")
        gesture = sum(state.get(k, 0.0) for k in self.details)
        amount = max(
            0.0, gesture, *(state.get(k, 0.0) - x for k, x in self.limits.items())
        )
        a = max(0.0, 1.0 - self.rate * amount)
        if self.smooth:
            a = a * a * (3.0 - 2.0 * a)
        a = a**self.exponent
        return a, 4.0 * a * (1.0 - a)

    def driver(self):
        names = [*self.limits, *self.details]
        if len(names) > len(string.ascii_letters):
            raise ValueError("Too many lip controls")
        symbols = dict(zip(names, string.ascii_letters))
        terms = [
            symbols[k] + (f"-{x:g}" if x else "")
            for k, x in self.limits.items()
            if x < 1.0
        ]
        terms.append("+".join(symbols[k] for k in self.details))
        expression = f"max(0,1-{self.rate:g}*max(0," + ",".join(terms) + "))"
        if self.smooth:
            expression = f"smoothstep(0,1,{expression})"
        if self.exponent != 1.0:
            expression = f"pow({expression},{self.exponent:g})"
        if len(expression) > 254:
            raise ValueError("Check driver capacity")
        return expression, {
            v: k for k, v in symbols.items() if self.limits.get(k, 0.0) < 1.0
        }


def roll(p, rings, *, angle=73.0, width=5.0, compression=0.72, end=1.04):
    """Build a smooth arc from both sets of knots, without index pairing."""
    b = np.asarray(rings)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or b.ndim != 3
        or b.shape[0] != 2
        or b.shape[1] < 7
        or b.shape[2] != 20
        or b.dtype.kind not in "iu"
        or b.min() < 0
        or b.max() >= len(p)
        or not 0.0 <= angle <= 90.0
        or not 0.5 < width < 12.0
        or not 0.0 < compression <= 1.0
        or not 0.5 < end < 1.3
    ):
        raise ValueError("Check lip coordinates or rotation")
    upper = np.c_[b[0, :, 12:0:-1], b[1, :, :13]]
    lower = np.c_[b[0, :, 12:19], b[1, :, 19:11:-1]]
    lines = [r[:, np.argsort(p[r[2], 0])] for r in (upper, lower)]
    lo = max(p[r[2], 0].min() for r in lines)
    hi = min(p[r[2], 0].max() for r in lines)
    center = 0.5 * (lo + hi)
    radius = 0.5 * (hi - lo)
    if radius < 5.0:
        raise ValueError("Check shared span in mm")
    x = np.linspace(lo, hi, 105)

    def interpolate(r):
        curve = p[r[2]]
        return np.stack([np.interp(x, curve[:, 0], v) for v in curve.T], axis=1)

    _, Y, Z = gaussian_filter1d(
        0.5 * (interpolate(lines[0]) + interpolate(lines[1])), 3.0, axis=0
    ).T
    # Compute once on the union of the two bands, including the shared corner.
    ix = np.unique(b[:, :7])
    v = p[ix]
    y = np.interp(v[:, 0], x, Y)
    z = np.interp(v[:, 0], x, Z)
    dy = v[:, 1] - y
    dz = v[:, 2] - z
    rad = np.hypot(dy, dz)
    g = ease(end, end - 0.12, abs(v[:, 0] - center) / radius) * ease(width, 0.2, rad)
    a = np.deg2rad(angle) * g
    dy = dy * (1.0 + (compression - 1.0) * g)
    out = p.astype(float).copy()
    out[ix, 1] = y + dy * np.cos(a) - dz * np.sin(a)
    out[ix, 2] = z + dy * np.sin(a) + dz * np.cos(a)
    return out - p
