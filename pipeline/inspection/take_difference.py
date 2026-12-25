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


def jaw_error(first, second, index, roots):
    """Check that the edit is rigidly attached and isolated to the given area.

    The independent reference sites define a proper rotation and translation
    per frame. Check each take in mm, not just the difference between them.
    """
    index, roots = np.asarray(index), np.asarray(roots)
    if (
        first.ndim != 3
        or first.shape != second.shape
        or first.shape[2] != 3
        or any(
            k.ndim != 1
            or k.dtype.kind not in "ui"
            or np.any(k < 0)
            or np.any(k >= first.shape[1])
            or len(np.unique(k)) != len(k)
            for k in [index, roots]
        )
        or np.intersect1d(index, roots).size
        or len(roots) < 3
        or not len(index)
        or not len(first)
    ):
        raise ValueError("Check jaw data")
    # Estimate the mandible from unchanged gingiva. The new teeth have no
    # vote in the alignment which tests their movement.
    f = first[:, roots].astype(float)
    if not np.isfinite(f).all():
        raise ValueError("Invalid moving reference")
    center = f.mean(axis=1, keepdims=True)
    centred = f - center
    u, s, vt = np.linalg.svd(centred[0].T @ centred)
    if np.min(s[:, 1]) < 1.0e-7:
        raise ValueError("Degenerate jaw reference")
    u[:, :, 2] *= np.linalg.det(u @ vt)[:, None]
    rotation = u @ vt
    outside = np.ones(first.shape[1], bool)
    outside[index] = False
    d0 = second[0, index].astype(float) - first[0, index]
    original = first[0, index].astype(float) - center[0]
    prior = edited = 0.0
    peak = root = local = other = world = 0.0
    for i in range(0, len(first), 12):
        sl = slice(i, i + 12)
        d = second[sl].astype(float) - first[sl]
        if not np.isfinite(d).all():
            raise ValueError("Bad take")
        moving = d[:, index]

        def norm(t):
            return float(np.linalg.norm(t, axis=2).max())

        expected = original @ rotation[sl] + center[sl]
        prior = max(prior, norm(first[sl][:, index] - expected))
        edited = max(edited, norm(second[sl][:, index] - expected - d0 @ rotation[sl]))
        peak = max(peak, norm(moving))
        root = max(root, norm(centred[sl] - centred[0] @ rotation[sl]))
        local = max(local, norm(moving - d0 @ rotation[sl]))
        other = max(other, norm(d[:, outside]))
        world = max(world, norm(moving - d0))
    n = int((np.linalg.norm(d0, axis=1) > 0.0005).sum())
    return dict(
        samples=len(first),
        sites=n,
        max_change=peak,
        motion_in_head=world,
        local_error=local,
        other=other,
        reference_error=root,
        before_slip=prior,
        after_slip=edited,
        ok=n > 0 and max(local, other, root, prior, edited) < 0.0005,
    )
