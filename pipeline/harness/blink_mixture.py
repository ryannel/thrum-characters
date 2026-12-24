"""Preserve the blink seam while another facial expression is active."""

import numpy as np
from scipy.spatial.transform import Rotation


def blink_fraction(aperture, preset):
    """Remove the blink contribution already present in an open-eyed pose."""
    if not 0 <= preset < 1:
        raise ValueError("Check open-eye reference")
    return float(np.clip((aperture - preset) / (1.0 - preset), 0.0, 1.0))


def roll_fit(v, d, center, radius, limit=7.0):
    """Fixed-centre rotation in normalized globe coordinates. No radial stretch."""
    if (
        v.shape != d.shape
        or v.ndim != 2
        or v.shape[1] != 3
        or len(v) < 4
        or np.any(radius <= 0)
        or not np.isfinite(v + d).all()
    ):
        raise ValueError("Invalid lid or eye shape")
    before = (v - center) / radius
    after = before + d / radius
    u, _, vt = np.linalg.svd(after.T @ before)
    R = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    rot = Rotation.from_matrix(R).as_rotvec()
    return rot * min(1.0, np.deg2rad(limit) / max(1e-8, np.linalg.norm(rot)))


def adjustment(v, blink, motion, outer, inner, center, radius, follow=0.72):
    """Replace the expression's differential at closure with one shared arc.

    The mouth, eyelid opening of the expression and closed neutral are unchanged.
    'motion' excludes the contribution of the blink key. Return a sparse field
    to add on the product of expression weight and voluntary blink fraction.
    """
    if not 0 <= follow <= 1 or v.shape != blink.shape or v.shape != motion.shape:
        raise ValueError("Check the expression")
    if len(outer) < 9 or len(inner) < 6 or not np.array_equal(outer[0], inner[0]):
        raise ValueError("The lid and lining must share a rim")
    if outer.min() < 0 or inner.min() < 0 or max(outer.max(), inner.max()) >= len(v):
        raise ValueError("Unknown rim vertices")
    ids = outer[1:5].ravel()
    rot = roll_fit(v[ids], motion[ids], center, radius) * follow
    R = Rotation.from_rotvec(rot).as_matrix()
    delta = np.zeros_like(v)
    for loop, first, last in ((inner, 3, 7), (outer, 4, 10)):
        x = np.clip((np.arange(len(loop)) - first) / (last - first), 0, 1)
        weight = 1 - x * x * (3 - 2 * x)
        c = (v[loop] + blink[loop] - center) / radius
        arc = (c @ (R.T - np.eye(3))) * radius
        delta[loop] = (arc - motion[loop]) * weight[:, None, None]
    return delta, rot
