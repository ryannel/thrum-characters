"""Spatial and rest-relative differences on matched material points in two takes."""

import numpy as np


def matching(a, b):
    """Require one expression schedule, attachment map and site order.

    Coordinates and triangle diagonals can change in an authored revision.
    Decoder-specific connectivity must have been checked before comparison.
    """
    r, m = a
    s, n = b
    if (
        any(r[k] != s[k] for k in ("names", "level", "fps", "steps"))
        or len(r["frames"]) != len(s["frames"])
        or not r["frames"]
    ):
        raise ValueError("Check capture schedule")
    for p, q in zip(r["frames"], s["frames"], strict=True):
        if any(p[k] != q[k] for k in ("action", "controls", "endpoint", "t")):
            raise ValueError("Changed performance")
    if any(
        not np.array_equal(m[k], n[k])
        for k in ("roots", "center", "soft", "joint", "origins")
    ):
        raise ValueError("Material sites or head frame changed")
    if r["frames"][0]["controls"] or r["frames"][0]["action"] != "rest":
        raise ValueError("Need shared rest")


def difference(x, y, *, relative=False, limit=4.0, chunk=12):
    """Return display bytes and full-precision per-frame peak, RMS and site index."""
    if (
        x.ndim != 3
        or y.shape != x.shape
        or x.shape[-1] != 3
        or not x.size
        or chunk < 1
        or not 1.0e-6 <= limit <= 1.0e4
    ):
        raise ValueError("Invalid comparison")
    z = y[0].astype(float) - x[0] if relative else 0.0
    result = np.empty(x.shape[:2], dtype="B")
    peak, site, rms = [], [], []
    for i in range(0, len(x), chunk):
        view = slice(i, i + chunk)
        d = y[view].astype(float) - x[view] - z
        u = np.linalg.norm(d, axis=2)
        if not np.isfinite(u).all():
            raise ValueError("Invalid movement")
        result[view] = np.minimum(200.0, np.rint(u * (200.0 / limit))).astype("B")
        peak.extend(u.max(1).tolist())
        site.extend(u.argmax(1).tolist())
        rms.extend(np.sqrt(np.mean(u**2, axis=1)).tolist())
    return result, dict(peak=peak, site=site, rms=rms, limit=limit)
