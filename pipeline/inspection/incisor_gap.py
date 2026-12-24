"""Visible incisor separation on corresponding rays in a fixed rest frame.

An occluding lip may change tooth area while the gap remains constant.
Measure the last upper and first lower pixel separately, and record how
many vertical chords actually see both. Never impute zero for missing data.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Chords:
    x: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    valid: np.ndarray
    step: float

    @property
    def gap(self):
        return self.lower - self.upper

    @property
    def width(self):
        return float(self.valid.sum() * self.step)

    def report(self):
        good = self.valid
        row = dict(width=self.width)
        if good.any():
            for k in ("upper", "lower", "gap"):
                a = getattr(self, k)[good]
                row[k] = float(np.median(a))
                row[k + "_mad"] = float(np.median(abs(a - row[k])))
        return row

    def compare(self, observed):
        if self.step != observed.step or not np.array_equal(self.x, observed.x):
            raise ValueError("Check common rays")
        both = observed.valid & self.valid
        row = dict(
            shared_mm=float(both.sum() * self.step),
            lost_mm=float((observed.valid & ~self.valid).sum() * self.step),
            extra_mm=float((self.valid & ~observed.valid).sum() * self.step),
        )
        if both.any():
            for k in ("upper", "lower", "gap"):
                e = (getattr(self, k) - getattr(observed, k))[both]
                row[k] = dict(
                    bias=float(np.median(e)),
                    mae=float(np.mean(abs(e))),
                    p90=float(np.quantile(abs(e), 0.90)),
                )
        return row


def sample(high, low, anchor, step, *, radius=9.0, minimum=0.40):
    """Measure pixel boundaries. Positive heights run down the frame.

    Reject crossed ordering and multiple-segment outliers per ray by keeping
    the longest contiguous run of each material. A partial incisor seen
    near a molar in profile cannot establish the central bite.
    """
    if (
        high.shape != low.shape
        or high.ndim != 2
        or high.dtype != bool
        or low.dtype != bool
        or not 0.0 < step < 2.0
        or not 0.0 < radius < 100.0
        or not 0.0 < minimum < 10.0
        or np.shape(anchor) != (2,)
        or not np.isfinite(anchor).all()
        or not high.size
    ):
        raise ValueError("Check arch frame")
    j = np.flatnonzero(abs(np.arange(high.shape[1]) - anchor[0]) * step <= radius)
    if not len(j):
        raise ValueError("Anchor outside frame")

    def span(mask):
        # Runs in the transposed binary strip. Stable tie-break towards the top.
        a = np.diff(np.pad(mask[:, j].T.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        ix, start = np.nonzero(a > 0)
        end = np.nonzero(a < 0)[1]
        h = end - start
        first = np.zeros(len(j))
        last = np.zeros(len(j))
        if len(h):
            order = np.lexsort((start, -h, ix))
            sel = order[np.r_[True, np.diff(ix[order]) > 0]]
            first[ix[sel]] = start[sel]
            last[ix[sel]] = end[sel]
        return first, last

    a, b = span(high)
    c, d = span(low)
    ok = ((b - a) * step >= minimum) & ((d - c) * step >= minimum) & (b <= c)
    return Chords(
        j, (b - 0.5 - anchor[1]) * step, (c - 0.5 - anchor[1]) * step, ok, step
    )
