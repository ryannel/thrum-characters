"""An eye-local support for eyelids sliding over the moving corneal apex."""

from dataclasses import dataclass
import numpy as np
from harness.entrance import domes, norm


@dataclass(frozen=True)
class Support:
    radius: float
    lift: float

    def __post_init__(self):
        # The maximum gradient of (1-d^2/R^2)^2 is 8/(3 sqrt(3) R).
        # A slope below one keeps axial displacement monotone in depth.
        if not (
            0.0 < self.lift <= 3.0
            and 4.0 < self.radius < 16.0
            and 8.0 * self.lift / (3.0 * np.sqrt(3.0) * self.radius) < 0.70
        ):
            raise ValueError("Check corneal clearance support")

    @classmethod
    def envelope(cls, points, cap, slack=0.15):
        if not 0.05 <= slack <= 0.60:
            raise ValueError("Check allowance")
        p = points[cap.ids]
        delta = cap.surface(points) - p
        z = delta @ cap.axes[2]
        if np.max(norm(delta - z[:, None] * cap.axes[2])) > 1.0e-7 or z.max() <= 0.3:
            raise ValueError("Check original eye")
        dist = norm(p - cap.center)
        # Bound the radius analytically from every changed material point.
        # A small centre allowance avoids division by zero at the pole.
        lift = float(z.max() + slack)
        r = dist / np.sqrt(1.0 - np.sqrt((np.maximum(z, 0.0) + 0.2 * slack) / lift))
        return cls(float(max(1.13 * cap.radius, r.max())), lift)

    def push(self, relative, axis):
        if (
            relative.ndim != 2
            or relative.shape[1] != 3
            or axis.shape != (3,)
            or not np.isfinite(relative).all()
            or not abs(norm(axis) - 1.0) < 2.0e-6
        ):
            raise ValueError("Check optical frame")
        d = np.sum(relative**2, axis=1) / self.radius**2
        return (self.lift * np.maximum(0.0, 1.0 - d) ** 2)[:, None] * axis


def carry(mesh, v, multiplier=1.0, width=1.0):
    if not (0.0 <= multiplier <= 1.6 and 0.7 <= width <= 1.4):
        raise ValueError("Check support scale")
    p, caps = domes(mesh, v)
    ids = np.unique(mesh.tri[mesh.part == 1])
    out = {}
    for s, cap in caps.items():
        w = Support.envelope(v, cap)
        active = Support(w.radius * width, w.lift)
        p[ids] += multiplier * active.push(v[ids] - cap.center, cap.axes[2])
        out[s] = active
    return p, caps, out
