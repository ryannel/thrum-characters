"""Bounds on the space available for exposed teeth in registered columns.

All positions are pixel boundaries in the same fixed image. No assumption
about tooth numbering, camera translation or symmetry. This is a necessary
test conditional on a visible upper edge, never a proof of 3D feasibility.
"""

from dataclasses import dataclass
import numpy as np


def _check(shape, *masks):
    if any(
        not isinstance(m, np.ndarray)
        or m.ndim != 2
        or not m.size
        or m.dtype != bool
        or m.shape != shape
        for m in masks
    ):
        raise ValueError("Check material masks")


def _first(mask):
    return np.argmax(mask, axis=0)


def _last(mask):
    return mask.shape[0] - np.argmax(mask[::-1], axis=0)


def _error(x, selected):
    if not selected.any():
        return None
    d = x[selected]
    return dict(
        bias=float(np.median(d)),
        mae=float(np.mean(abs(d))),
        p90=float(np.quantile(abs(d), 0.9)),
    )


def _residual(y, lo, hi):
    return y - np.clip(y, lo, hi)


@dataclass(frozen=True)
class Window:
    shape: tuple
    x: np.ndarray
    step: float
    upper: np.ndarray
    lower: np.ndarray
    exposure: np.ndarray
    floor: np.ndarray

    @property
    def width(self):
        return float(len(self.x) * self.step)

    @property
    def gaps(self):
        return np.maximum(0.0, self.lower - self.upper[::-1])

    def check(self, high, low, opening, *, allowance=0.0):
        """For fixed camera, upper edge and aperture, allow any lower boundary.

        g_min + h_min must fit between the upper edge and the last open
        pixel, even if the visible lower enamel is discontinuous. A missing
        tooth never becomes a zero-gap success. Allowance is an additional
        one-sided tolerance on the *total* space in projected units.
        """
        _check(self.shape, high, low, opening)
        if (
            not np.isfinite(allowance)
            or allowance < 0
            or (high & low).any()
            or ((high | low) & ~opening).any()
        ):
            raise ValueError("Check visible layers")
        step = self.step

        def strip(mask):
            return mask[:, self.x]

        u = strip(high)
        bottom = strip(low)
        lid = _last(strip(opening)) * step
        edge = _last(u) * step
        start = _first(bottom) * step
        height = bottom.sum(0) * step
        a = u.any(0)
        b = bottom.any(0)
        common = a & b & (edge <= start)
        gap = self.gaps

        # The upper row or the aperture can still be wrong in 3D.
        # Let the observed aperture expand all the way to its outer bound
        # as a second, more generous test of the fixed upper edge.
        def fit(floor):
            miss = np.maximum(
                gap[0] + self.exposure[0] - (floor - edge) - allowance, 0.0
            )
            return dict(
                rejected_mm=float(np.count_nonzero(a & (miss > 1.0e-8)) * step),
                shortage=_error(miss, a),
            )

        return dict(
            width=self.width,
            upper_mm=float(a.sum() * step),
            lower_mm=float(b.sum() * step),
            both_mm=float(common.sum() * step),
            reversed_mm=float((a & b & ~common).sum() * step),
            upper=_error(_residual(edge, *self.upper), a),
            lower=_error(_residual(start, *self.lower), b),
            gap=_error(_residual(start - edge, *gap), common),
            height=_error(_residual(height, *self.exposure), np.ones(len(a), bool)),
            actual=fit(lid),
            possible=fit(self.floor),
        )


def window(upper, lower, aperture, center, step, *, radius=9.0, minimum=0.4):
    """Use only columns with support for both arches, preserving unknowns.

    Upper and lower are (certain, possible) visible masks. Aperture is the
    possible opening. Unions widen bounds. They are never used as labels.
    """
    top, wide = upper
    base, broad = lower
    shape = np.shape(aperture)
    _check(shape, top, wide, base, broad, aperture)
    if (
        (top & ~wide).any()
        or (base & ~broad).any()
        or (base & top).any()
        or ((base | top) & ~aperture).any()
    ):
        raise ValueError("Inconsistent supports")
    if not np.isfinite([center, step, radius, minimum]).all() or not (
        0 <= center < shape[1] and 0 < step < 2 and 0 < radius and 0 < minimum
    ):
        raise ValueError("Invalid sampling window")
    x = np.flatnonzero(
        (np.abs(np.arange(shape[1]) - center) * step <= radius)
        & (top.sum(0) * step >= minimum)
        & (base.sum(0) * step >= minimum)
        & (_last(top) <= _first(base))
    )

    # An extreme pixel of any admissible subset is bounded by the
    # extremes of the smaller and larger masks. This remains conservative
    # when possible regions overlap or a column contains two crowns.
    def take(*values):
        return np.stack(values)[:, x].astype(float) * step

    return Window(
        shape,
        x,
        step,
        take(_last(top), _last(wide)),
        take(_first(broad), _first(base)),
        take(base.sum(0), broad.sum(0)),
        _last(aperture)[x] * step,
    )
