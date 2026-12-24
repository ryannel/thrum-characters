"""Audit an application's playback against a prescribed motion in material space.

Supply trajectories in one fixed or joint-local metric frame. This tests that
a declared change was delivered. Whether that change was anatomically correct
is a separate comparison against the external observations.
"""

from dataclasses import dataclass
import numpy as np


def rounded(x):
    return round(float(x), 5)


def blend(first, last, s):
    if not 0.0 <= s <= 1.0:
        raise ValueError("Check exposure")
    return {
        k: (1.0 - s) * first.get(k, 0.0) + s * last.get(k, 0.0)
        for k in sorted(first.keys() | last.keys())
    }


def half(x):
    idx = np.flatnonzero(x >= 0.5)
    if not len(idx):
        return None
    j = int(idx[0])
    if not j:
        return 0.0
    return j - 1 + (0.5 - x[j - 1]) / (x[j] - x[j - 1])


@dataclass
class Segment:
    """Fixed endpoint response and its normalizer per material region."""

    first: np.ndarray
    travel: np.ndarray
    bins: dict
    weights: np.ndarray
    floor: float

    @classmethod
    def from_targets(cls, first, last, regions, floor, weights=None):
        a, b = [np.asarray(z, dtype=float) for z in (first, last)]
        ids = np.asarray(regions)
        w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
        if (
            a.ndim != 2
            or a.shape[1] != 3
            or a.shape != b.shape
            or not len(a)
            or not np.isfinite(a + b).all()
            or ids.shape != (len(a),)
            or not np.isfinite(floor)
            or floor <= 0.0
            or w.shape != ids.shape
            or not np.isfinite(w).all()
            or w.min() < 0.0
        ):
            raise ValueError("Check material trajectories")
        d = b - a
        bins = {}
        for name in np.unique(ids):
            i = np.flatnonzero((ids == name) & (w > 0.0))
            if not len(i):
                raise ValueError("No area")
            m = float(np.sum(w[i]))
            mag = float(np.sqrt((np.sum(d[i] ** 2, axis=1) @ w[i]) / m))
            bins[str(name)] = (i, m, mag)
        return cls(a, d, bins, w, float(floor))

    def observe(self, value):
        x = np.asarray(value, dtype=float)
        if x.shape != self.first.shape or not np.isfinite(x).all():
            raise ValueError("Missing or reordered motion samples")
        y = x - self.first
        dot = np.einsum("ij,ij->i", y, self.travel)
        sq = np.einsum("ij,ij->i", y, y)
        result = {}
        for name, (i, area, mag) in self.bins.items():
            w = self.weights[i]
            q = float(dot[i] @ w) / area
            u = float(sq[i] @ w) / area
            gain = q / mag**2 if mag >= self.floor else 0.0
            off = np.sqrt(max(0.0, u - q * gain))
            result[name] = (gain, float(off))
        return result

    def audit(self, curve, values, fps, *, fraction=0.12):
        s = np.asarray(curve, dtype=float)
        if (
            s.ndim != 1
            or len(s) < 5
            or len(s) != len(values)
            or not np.isfinite(s).all()
            or not np.isfinite(fps)
            or fps <= 0.0
            or not 0.0 < fraction < 1.0
            or s[0] != 0.0
            or s[-1] != 1.0
            or (np.diff(s) < 0.0).any()
        ):
            raise ValueError("Expected complete ordered transition")
        out = {}
        for name, (ids, area, mag) in self.bins.items():
            a, r = np.array([v[name] for v in values], dtype=float).T
            if not np.isfinite(a + r).all():
                raise ValueError("Check measurements")
            lag = half(a)
            if lag is not None:
                lag -= half(s)
            err = np.hypot((a - s) * mag, r)
            peak = int(err.argmax())
            sample = dict(
                expected_mm=rounded(mag),
                peak_error_mm=rounded(err[peak]),
                worst=peak,
                orthogonal_mm=rounded(max(r)),
                vertices=len(ids),
            )
            if mag < self.floor:
                # A quiet reference still has to catch stray deformation.
                flag = "leak" if max(r) > self.floor * 2.0 else "below_floor"
                out[name] = dict(sample, status=flag)
                continue
            score = dict(
                exposure=[rounded(x) for x in a],
                lag_ms=None if lag is None else rounded(lag * 1000.0 / fps),
                error_fraction=rounded(max(err) / mag),
            )
            budget = max(fraction * mag, 0.75 * self.floor)
            flag = "delivered"
            if max(err) > budget:
                if max(a) < 0.16:
                    flag = "missing" if min(a) > -0.16 else "opposed"
                elif abs(a[0]) > fraction or abs(a[-1] - 1.0) > fraction:
                    flag = "endpoint"
                elif lag is not None and abs(lag) >= 0.8:
                    flag = "timing"
                elif max(r) > budget:
                    flag = "off_path"
                else:
                    flag = "exposure"
            out[name] = dict(sample, **score, status=flag)
        return out
