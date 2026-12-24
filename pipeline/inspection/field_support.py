"""Evaluate *where* two inferred surfaces put a visible seam.

Detector maps must have been registered to the same observation. No search
for a camera or a warp. A silhouette belongs to this image only. Matching
the contour does not identify a shared material point across views.
"""

import numpy as np
from scipy.ndimage import map_coordinates


def scan(left, right, step, reach=2.4, gap=0.8):
    """Horizontal lines with resolved support on both sides of a vertical seam."""
    if (
        left.shape != right.shape
        or left.ndim != 2
        or left.dtype != bool
        or right.dtype != bool
        or not 0.02 <= step <= 0.4
        or not 0 < gap < reach
    ):
        raise ValueError("Check binary regions and scale")
    y = np.where(left.any(1) & right.any(1))[0]
    if not len(y):
        return None
    l = left.shape[1] - 1 - left[y, ::-1].argmax(1)
    r = right[y].argmax(1)
    x = 0.5 * (l + r)
    a = np.rint(x - reach / step).astype(int)
    b = np.rint(x + reach / step).astype(int)
    good = (abs(r - l) <= 1 + gap / step) & (a >= 0) & (b < left.shape[1])
    i = np.where(good)[0]
    i = i[left[y[i], a[i]] & right[y[i], b[i]]]
    if len(i) * step < 1.28:
        return None
    # Keep one contiguous run. Do not equate separated slivers of a region.
    ix = max(np.split(i, np.where(np.diff(y[i]) != 1)[0] + 1), key=len)
    if len(ix) * step < 1.28:
        return None
    return np.column_stack([x[ix], y[ix]])


def profile(lines, field, step):
    """Turn and height relative to samples 0.80 mm to either side.

    Offsets are measured in image-plane units at nominal subject scale.
    A positive signal points into a recess. The chord removes an arbitrary
    offset and linear tilt. A side-on occlusion need not show a recess.
    """
    if lines is None:
        return {}
    if (
        np.ndim(lines) != 2
        or lines.shape[1] != 2
        or not np.isfinite(lines).all()
        or not 0.02 <= step <= 0.4
        or field.normal.shape != (*field.valid.shape, 3)
        or field.z.shape != field.valid.shape
        or field.valid.dtype != bool
    ):
        raise ValueError("Invalid surface reading")
    dx = np.arange(-15, 16) * 0.16
    x = lines[:, 0, None] + dx[None] / step
    y = np.broadcast_to(lines[:, 1, None], x.shape)
    coords = np.stack((y, x))

    def sample(data):
        return map_coordinates(
            data.astype(float),
            coords,
            order=1,
            mode="constant",
            cval=0,
            prefilter=False,
        )

    valid = sample(field.valid) > 0.999
    ok = np.all(valid, axis=1)
    if ok.sum() * step < 1.28 or ok.mean() < 0.5:
        return {}

    def summarize(matrix):
        axes = dx[5:-5]
        curve = np.median(matrix, axis=0)
        if not np.isfinite(curve).all():
            raise ValueError("Invalid value on a supported seam")
        peak = int(np.argmax(curve))
        center = curve[len(curve) // 2]
        return dict(
            n=int(ok.sum()),
            n0=len(ok),
            peak_mm=float(axes[peak]),
            peak=float(curve[peak]),
            center=float(center),
            flank=float(max(curve[0], curve[-1])),
            curve=curve.tolist(),
        )

    a = sample(field.normal[..., 0])[ok]
    b = sample(field.normal[..., 2])[ok]
    angle = np.rad2deg(np.arctan2(a, b))
    z = sample(field.z)[ok]
    return dict(
        turn=summarize(angle[:, :-10] - angle[:, 10:]),
        depth=summarize(0.5 * (z[:, :-10] + z[:, 10:]) - z[:, 5:-5]),
    )


def supported(series, tolerance=0.64):
    """Require the positive peak and the location on every repeat."""
    if not series or not 0 < tolerance < 1.6:
        raise ValueError("Check peak rule")
    if any(v is None for v in series):
        return dict(status="insufficient")
    if any(
        not all(np.isfinite(v[k]) for k in ("peak_mm", "center", "peak", "flank"))
        for v in series
    ):
        raise ValueError("Invalid measurement")
    winner = all(
        v["center"] > max(0.0, v["flank"]) and abs(v["peak_mm"]) <= tolerance
        for v in series
    )
    return dict(
        status="localized" if winner else "unresolved",
        offsets=[v["peak_mm"] for v in series],
        intensity=float(np.median([v["center"] for v in series])),
        advantage=float(min(v["center"] - max(0.0, v["flank"]) for v in series)),
    )


def diagonal(z, support):
    """Measure a four-cell carrier in raw detector coordinates.

    The mixed difference rejects constant and first-order signals along
    either axis. Report both diagonals. No filtering is applied to output.
    """
    if (
        z.shape != support.shape
        or z.ndim != 2
        or support.dtype != bool
        or not np.isfinite(z[support]).all()
    ):
        raise ValueError("Check depth tile")
    ok = support[:-1, :-1] & support[1:, 1:] & support[:-1, 1:] & support[1:, :-1]
    # Estimate both harmonics on *complete* cells. On an unbalanced
    # support a median by phase alone aliases the two diagonals.
    h, w = (np.asarray(ok.shape) // 4) * 4
    if not h or not w:
        return None

    def cells(a):
        return a[:h, :w].reshape(h // 4, 4, w // 4, 4).transpose(0, 2, 1, 3)

    good = cells(ok).all((2, 3))
    if good.sum() < 16:
        return None
    z = z.astype(float)
    r = 0.5 * (z[:-1, :-1] + z[1:, 1:] - z[:-1, 1:] - z[1:, :-1])
    blocks = cells(r)[good]
    y, x = np.indices((4, 4))

    def strength(sign):
        phase = np.exp(0.5j * np.pi * (x + sign * y))
        v = (blocks * phase).mean((1, 2)) * 2
        return float(np.hypot(np.median(v.real), np.median(v.imag)))

    return dict(samples=int(good.sum() * 16), minus=strength(-1), plus=strength(1))
