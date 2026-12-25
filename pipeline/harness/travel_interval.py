"""An intermediate corrective confined between two protected actuator settings."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Pulse:
    lo: float
    hi: float
    power: int

    def __post_init__(self):
        if not (
            0.0 <= self.lo < self.hi <= 1.0
            and 1 <= self.power <= 12
            and type(self.power) is int
        ):
            raise ValueError("Check actuator interval")

    @classmethod
    def from_samples(cls, guarded, offending):
        fixed = np.asarray([0.0, *guarded, 1.0], float)
        x = np.asarray(offending, float)
        if (
            x.ndim != 1
            or not len(x)
            or not np.isfinite(np.r_[fixed, x]).all()
            or min(fixed) < 0.0
            or max(fixed) > 1.0
            or min(x) <= 0.0
            or max(x) >= 1.0
        ):
            raise ValueError("Check endpoints")
        lo = float(fixed[fixed < x.min()].max())
        hi = float(fixed[fixed > x.max()].min())
        if np.any((fixed > lo) & (fixed < hi)):
            raise ValueError("Repair the protected sample or split the interval")
        # A late contact needs a late maximum. The regularized curve
        # vanishes at both ends, with no change below the lower lock.
        peak = (np.median(x) - lo) / (hi - lo)
        power = int(np.clip(np.round(peak / (1.0 - peak)), 2, 12))
        return cls(lo, hi, power)

    @property
    def scale(self):
        z = self.power / (self.power + 1.0)
        return 1.0 / (z**self.power * (1.0 - z))

    def weight(self, t):
        x = np.clip((np.asarray(t, float) - self.lo) / (self.hi - self.lo), 0.0, 1.0)
        if not np.isfinite(x).all():
            raise ValueError("Invalid control")
        return self.scale * x**self.power * (1.0 - x)

    def driver(self):
        x = f"clamp((c-{self.lo:.12g})/{self.hi-self.lo:.12g},0,1)"
        return f"{self.scale:.14g}*pow({x},{self.power})*(1-{x})"
