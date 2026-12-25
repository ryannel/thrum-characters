"""Identify the moving arch and distinguish root insertions from opposite-jaw hits."""

from dataclasses import dataclass
import numpy as np
from inspection.crown_address import name
from inspection.tooth_depth import order
from inspection.contacts import MATERIALS


@dataclass(frozen=True)
class Attachments:
    # Per triangle. -1 is the upper arch, +1 is the mandible.
    side: np.ndarray
    slot: np.ndarray
    part: np.ndarray

    @classmethod
    def from_open(cls, p, t, r, q):
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or p.shape != q.shape
            or not np.isfinite(p + q).all()
            or t.ndim != 2
            or t.shape[1] != 3
            or r.shape != (len(t),)
            or t.dtype.kind not in "ui"
            or r.dtype.kind not in "ui"
            or np.any(r < 0)
            or np.any(r >= len(MATERIALS))
            or not len(t)
            or t.min() < 0
            or t.max() >= len(p)
        ):
            raise ValueError("Check geometry and materials")
        arch = np.isin(r, [4, 6])
        moving = np.linalg.norm(q - p, axis=1) > 0.05
        if np.any(np.ptp(moving[t[arch]].astype(int), axis=1)):
            raise ValueError("Mixed arch motion")
        side = np.zeros(len(t), dtype=np.int8)
        side[arch] = np.where(moving[t[arch, 0]], 1, -1)
        slots = np.zeros(len(t), int)
        for k in (-1, 1):
            use = (side == k) & (r == 4)
            slots[use] = order(p, t[use])[0] + (20 if k == 1 else 0)
            if not np.any((side == k) & (r == 6)):
                raise ValueError("Check gingiva")
        return cls(side, slots, r.copy())

    def keep(self, pairs):
        """Keep hard arch-on-arch contact across opposing gum and crown surfaces."""
        a, b = pairs.T
        insert = ((self.part[a] == 4) & (self.part[b] == 6)) | (
            (self.part[a] == 6) & (self.part[b] == 4)
        )
        return ~(insert & (self.side[a] == self.side[b]) & (self.side[a] != 0))

    def label(self, i):
        if self.slot[i]:
            return name(int(self.slot[i]))
        if self.part[i] == 6:
            return "lower gum" if self.side[i] > 0 else "upper gum"
        return MATERIALS[self.part[i]]

    def groups(self, pairs):
        groups = {}
        for i, j in pairs[self.keep(pairs)]:
            k = " / ".join(sorted([self.label(i), self.label(j)]))
            groups[k] = groups.get(k, 0) + 1
        return groups
