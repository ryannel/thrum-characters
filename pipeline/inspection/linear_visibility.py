"""Sufficient linear constraints for preserving overlap over uncertain visibility."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Budget:
    total: int
    minimum: int
    least: float
    most: float

    @classmethod
    def from_masks(cls, earlier, core, possible):
        if (
            earlier.shape != core.shape
            or earlier.shape != possible.shape
            or any(q.dtype != bool or not q.size for q in (earlier, core, possible))
            or np.any(core & ~possible)
            or not np.any(core)
        ):
            raise ValueError("Check supported masks")
        n = int(earlier.sum())
        u = int(core.sum())
        lo = 2 * int((earlier & core).sum()) / (n + int(possible.sum()))
        hi = min(1.0, 2 * int((earlier & possible).sum()) / (n + u))
        return cls(n, u, lo, hi)

    def loss(self, delta, guaranteed, tolerance):
        """Two linear costs, each with a common upper bound.

        delta is the change in predicted pixel count. guaranteed is added
        core minus removed possible pixels. For a fixed target T, Dice
        change is (2 * change in hits - previous Dice * delta) divided
        by (new count + size of T). Bound the denominator below and
        test both extremes of the prior Dice. Contributions add exactly
        when changed pixels are disjoint. Re-evaluate the combined result.
        """
        delta = np.asarray(delta, float)
        g = np.asarray(guaranteed, float)
        if (
            delta.shape != g.shape
            or not np.isfinite(delta).all()
            or not np.isfinite(g).all()
            or not 0 <= tolerance <= 1
            or np.any(delta < -self.total)
        ):
            raise ValueError("Check overlap contributions")
        rows = np.stack(
            [(end - tolerance) * delta - 2 * g for end in (self.least, self.most)]
        )
        return rows, tolerance * (self.total + self.minimum)
