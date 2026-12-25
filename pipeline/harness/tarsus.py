"""Couple the depth of the moving lid to the front of the same strip."""

import numpy as np


def tether(v, d, outer, inner, center, radius, strength=0.6):
    """Share tangential motion between the visible face and buried edge.

    A field on the lower cheek can move the rim towards the exterior and
    back through it when several weak controls add. Derive a local rotation
    per column from the outer lid, then interpolate only its tangential
    displacement into the lining. Preserve the authored radial response.
    """
    if (
        v.ndim != 2
        or v.shape != d.shape
        or v.shape[1] != 3
        or not np.isfinite(v + d).all()
        or center.shape != (3,)
        or radius.shape != (3,)
        or not np.isfinite(center + radius).all()
        or not (radius > 0).all()
        or not 0 <= strength <= 1
    ):
        raise ValueError("Check geometry or strength")
    for strip in (outer, inner):
        if (
            strip.ndim != 2
            or strip.shape[1] != 28
            or len(strip) < 8
            or strip.dtype.kind not in "ui"
            or strip.min() < 0
            or strip.max() >= len(v)
            or np.unique(strip).size != strip.size
        ):
            raise ValueError("Check lid indices")
    if len(np.intersect1d(outer, inner)) != 28 or not np.array_equal(
        outer[0], inner[0]
    ):
        raise ValueError("Check rim")
    x = (v - center) / radius
    delta = d / radius
    # In a local spherical frame a least-squares tangential displacement
    # corresponds to a small angular change. Smooth along the margin.
    ids = outer[1:5]
    r2 = np.sum(x[ids] ** 2, axis=2, keepdims=True)
    if np.min(r2) < 0.25 or np.min(np.linalg.norm(x[inner[:5]], axis=2)) < 0.5:
        raise ValueError("Unexpected globe radius")
    omega = (np.cross(x[ids], delta[ids]) / r2).mean(axis=0)
    omega = (np.roll(omega, 1, axis=0) + 4 * omega + np.roll(omega, -1, axis=0)) / 6
    target = d.copy()
    for ring, w in [
        (inner, [1.0, 0.82, 0.46, 0.20, 0.045]),
        (outer[1:], [0.45, 0.16, 0.03]),
    ]:
        group = ring[: len(w)]
        a = x[group]
        b = delta[group]
        radial = (
            a * (b * a).sum(axis=2, keepdims=True) / (a * a).sum(axis=2, keepdims=True)
        )
        desired = radial + np.cross(omega[None], a)
        target[group] += strength * np.array(w)[:, None, None] * (desired - b) * radius
    return target
