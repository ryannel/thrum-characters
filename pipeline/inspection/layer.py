"""Audit one modifier, holding the pose, topology and all other controls fixed.

This compares two evaluations in the same frame and coordinate system.
It is intentionally sensitive to a normal reversing. It is not a test of
the direction of a surface after a large skeletal rotation.
"""

import numpy as np
from .dynamics import norm, stretch


def halves(q):
    """Cover both choices per face. Keep the four triangles contiguous."""
    return np.stack([np.roll(q, -i, axis=1)[:, :3] for i in range(4)], axis=1).reshape(
        -1, 3
    )


def measure(before, after, quads, parents, *, tol=1.0e-5):
    """Report worst location and area of affected *quads* just once.
    Length and tolerance in mm. Reversed here means over 90 degrees
    relative to the pose with this modifier disabled.
    """
    a, b = np.asarray(before, float), np.asarray(after, float)
    q, p = np.asarray(quads), np.asarray(parents)
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or a.shape != b.shape
        or not len(q)
        or q.shape != (len(q), 4)
        or q.dtype.kind not in "ui"
        or q.min() < 0
        or q.max() >= len(a)
        or p.shape != (len(q),)
        or p.dtype.kind not in "ui"
        or p.min() < 0
        or not np.isfinite(a + b).all()
        or not 0 <= tol <= 0.1
    ):
        raise ValueError("Check layer correspondence")
    travel = norm(b - a)
    sel = np.flatnonzero(travel[q].max(1) > tol)
    if not len(sel):
        return dict(active=0, status="inactive")
    tri = halves(q[sel])
    lo, hi, area = stretch(a, b, tri).T

    def w(v):
        x, y, z = v[tri].transpose(1, 0, 2)
        return np.cross(y - x, z - x)

    n, m = w(a), w(b)
    cosine = np.sum(n * m, axis=1) / np.maximum(1.0e-20, norm(n) * norm(m))
    # Mean of the two triangulated areas for a nonplanar face.
    surface = norm(n).reshape(-1, 4).sum(1) * 0.25
    short = (lo < 0.25).reshape(-1, 4).any(1)
    turned = (cosine <= 0.0).reshape(-1, 4).any(1)
    long = (hi > 3.0).reshape(-1, 4).any(1)
    status = (
        "failed"
        if np.any(short | turned | long)
        else "inspect" if lo.min() < 0.5 or hi.max() > 2 else "close"
    )

    def site(i):
        j = sel[i // 4]
        return dict(
            face=int(j),
            parent=int(p[j]),
            half=int(i % 4),
            nodes=tri[i].tolist(),
            stretches=[float(lo[i]), float(hi[i])],
            area_ratio=float(area[i]),
            cosine=float(cosine[i]),
        )

    return dict(
        status=status,
        active=len(sel),
        travel_mm=float(travel[q[sel]].max()),
        short=float(lo.min()),
        long=float(hi.max()),
        area_ratio=float(area.min()),
        cosine=float(cosine.min()),
        short_mm2=float(surface[short].sum()),
        long_mm2=float(surface[long].sum()),
        reversed_mm2=float(surface[turned].sum()),
        affected_mm2=float(surface.sum()),
        worst_short=site(lo.argmin()),
        worst_long=site(hi.argmax()),
        worst_turn=site(cosine.argmin()),
    )
