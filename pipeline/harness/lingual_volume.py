"""A deformable tongue with a mobile blade, quiet root and volume targets."""

import numpy as np
from scipy.optimize import brentq
from base import unit, ramp
from harness.occlusal_slide import jaw


def closed(t, n):
    if t.ndim != 2 or t.shape[1] != 3 or t.min() < 0 or t.max() >= n:
        raise ValueError("Check triangles")
    edges = np.column_stack([t.ravel(), np.roll(t, -1, 1).ravel()])
    pair = np.sort(edges, axis=1)
    _, inv, counts = np.unique(pair, axis=0, return_inverse=True, return_counts=True)
    orientation = np.bincount(inv.ravel(), (edges[:, 0] < edges[:, 1]) * 2.0 - 1.0)
    if np.any(counts != 2) or np.any(orientation != 0):
        raise ValueError("Need a closed, consistently oriented surface")


def volume(x, tri):
    """Signed volume enclosed by a closed triangular surface, in cubic mm."""
    a, b, c = (x - x.mean(0))[tri].transpose(1, 0, 2)
    return float(np.sum(np.einsum("ni,ni->n", np.cross(a, b), c)) / 6.0)


def conserve(vertices, tri, goal, band, factors=(0.28, 1.0, 0.08)):
    """Find a bounded, dorsoventral bulge away from the tip and root."""
    start = volume(vertices, tri)
    if (
        start <= 0
        or not np.isfinite(goal)
        or goal <= 0
        or np.min(band) < 0
        or not np.any(band > 0)
    ):
        raise ValueError("Invalid signed volume")
    x = vertices - vertices.mean(0)
    gradient = np.zeros_like(x)
    for k in range(3):
        a, b, c = np.roll(tri, k, axis=1).T
        np.add.at(gradient, a, np.cross(x[b], x[c]))
    direction = unit(gradient) * band[:, None] * np.asarray(factors)
    change = brentq(lambda a: volume(vertices + direction * a, tri) - goal, -1.9, 8.0)
    return vertices + direction * change


def calibrate(
    v,
    faces,
    seam,
    skeleton,
    extended,
    *,
    advance=5.4,
    width=1.19,
    height=1.52,
    drop=0.32,
    follow=0.94
):
    """Return a rest surface and deltas for jaw opening and protrusion.

    Canonical landmarks are fractions of the existing tongue length. The
    narrow lower dental arch limits excursion at its anterior surface.
    """
    closed(faces, len(v))
    q = v - seam
    scale = np.ptp(q[:, 2]) / 57.0
    if not (0.67 < scale < 1.46) or not np.isfinite(v).all():
        raise ValueError("Check tongue geometry and units")
    x, y, z = (q / scale).T
    # First bring the tongue into the dental frame using smooth longitudinal
    # weights. Preserve all original material points and the fixed rear seam.
    w = ramp(-78, -36, z)
    lift = ramp(-84, -44, z)
    front = ramp(-63, -28, z)
    band = ramp(-85, -64, z) * ramp(-27, -43, z)
    p = q.copy()
    p[:, 0] *= 1 + (width - 1) * w
    p[:, 2] += advance * front * scale
    center = -4.0 + 1.2 * ramp(-38, -54, z)
    p[:, 1] += ((y - center) * (height - 1) * w - drop * front) * scale
    p += seam
    target = volume(p, faces)
    hinged = jaw(
        p,
        1.0,
        skeleton["basis"][0],
        float(skeleton["angle"]),
        skeleton["pivot"] * 1.0e3,
        skeleton["glide"][0] * 1.0e3,
    )
    opened = p + (hinged - p) * np.c_[lift, follow * lift, lift]
    full = conserve(opened, faces, target, band)
    # Retain dorsoventral thickness in the distal blade. A global volume
    # constraint alone can hide a paper-thin tip by swelling the rear.
    reach = extended.copy()
    mobility = ramp(-61, -33, z)
    reach[:, 1] += ((y + 4.3) * 0.64 + 0.45) * mobility * scale
    reach[:, 0] += q[:, 0] * 0.17 * mobility
    out = conserve(reach, faces, target, band)
    A = full - p
    B = out - (p + 0.68 * A)
    # A linear interpolation of shapes does not conserve volume. Give each
    # movement an editable midpoint, weighted by 4t(1-t) at playback.
    between = p + 0.5 * A
    half = p + 0.68 * A + 0.5 * B
    mid = conserve(between, faces, target, band) - between
    # During extension hold the body at its supported opening.
    half = half + 4 * 0.68 * 0.32 * 0.5 * mid
    out_mid = conserve(half, faces, target, band) - half
    keys = dict(Basis=p, jawOpen=A, tongueOut=B, opening_mid=mid, extension_mid=out_mid)
    for k in ("jawForward", "jawLeft", "jawRight"):
        side = p + skeleton["Tongue__" + k] * 1.0e3
        keys[k] = conserve(side, faces, target, band) - p
    return keys


def position(keys, a, b):
    if not 0 <= a <= 1 or not 0 <= b <= 1:
        raise ValueError("Outside calibrated travel")
    return (
        keys["Basis"]
        + a * keys["jawOpen"]
        + b * keys["tongueOut"]
        + 4 * a * (1 - a) * (1 - b) * keys["opening_mid"]
        + 4 * b * (1 - b) * keys["extension_mid"]
    )
