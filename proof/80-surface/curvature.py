"""Only fair unsupported bends. Infer support from differences at the first hit."""

import cv2
import numpy as np
from base import unit, ramp
from depth.shell.evidence import render, share
from depth.shell.outline import constraints
from depth.shell.surface import average, normals
from depth.shell.fairing import smooth, iterations
from depth.shell.match import dot
from depth.shell.field_axis import field_axis
from depth.shell.normal_fit import scalar
from depth.shell.safety import safe


def arc(field, mask, step):
    """Strongest change of a normal over four chords. No cross-mask samples."""
    size = 2 * step + 1
    valid = (
        cv2.erode(
            np.uint8(mask),
            np.ones((size, size), "uint8"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    score = np.zeros(mask.shape, "f")
    if min(mask.shape) > 2 * step:
        a = np.s_[step:-step, step:-step]
        for b in (
            np.s_[: -2 * step, step:-step],
            np.s_[2 * step :, step:-step],
            np.s_[step:-step, : -2 * step],
            np.s_[step:-step, 2 * step :],
        ):
            diff = field[a] - field[b]
            score[a] = np.maximum(score[a], dot(diff, diff))
    return np.sqrt(np.where(valid, score, 0.0)), valid


def unsupported(v, t, images, span, g, n, *, pitch, band, agreement, difference):
    """Conflicting rotations must not cancel. Match and mismatch vote separately."""
    target = np.zeros(len(v), "f")
    held = np.zeros_like(target)
    amount = np.zeros_like(target)
    step = iterations(v, t, span * 0.013)
    for e in images:
        c, m, sdf, z, ref, quality, _ = constraints(e, pitch * span)
        a = render(v, t, n, c, m.shape)
        seen = a[2] & m & (quality > 0.55)
        k = max(1, int(round(band * span * c.scale)))
        x, inside = arc(a[0], seen, k)
        y, _ = arc(ref, seen, k)
        err = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * dot(a[0], ref)))
        # Every camera sees the same mesh. Detect a strong, displaced
        # edge even if the average normal in a wider window matches.
        active = ramp(agreement, difference, err)
        excess = ramp(agreement * 0.35, difference, x - y)
        extra = np.maximum(active * ramp(0.13, 0.74, x), excess)
        retained = (
            ramp(0.12, 0.45, y) * (1.0 - active) * (1.0 - ramp(0.06, 0.32, abs(x - y)))
        )
        den = inside * ramp(0.04, 0.71, np.minimum(a[0][:, :, 2], ref[:, :, 2]))
        data = np.zeros((len(v), 2))
        share(data, a, np.stack([extra, den * 0.0 + 1.0], -1), den, t)
        # Keep identical normalization for positive and negative evidence.
        view = np.zeros_like(data)
        share(view, a, np.stack([retained, den * 0.0 + 1.0], -1), den, t)
        m1, m2, w = smooth(
            g, np.float32(np.column_stack([data[:, 0], view[:, 0], data[:, 1]])), step
        ).T
        visible = ramp(0.015, 0.37, w * (pitch / 0.006) ** 2)
        q = visible / np.maximum(w, 1.0e-6)
        target = np.maximum(target, q * m1)
        held = np.maximum(held, q * m2)
        amount = np.maximum(amount, visible)
    return target, held, amount


def relax(
    v,
    t,
    images,
    span,
    *,
    pitch=0.006,
    band=0.024,
    radius=0.087,
    influence=0.052,
    base=0.118,
    top=0.315,
    agreement=0.177,
    difference=0.56,
    reach=0.038,
    limit=0.026,
    passes=4,
    retain=0.28,
    contact=0.81,
    guard=0.88,
    inflate=0.21,
    source=0.035,
    full=0.26,
    redistribute=0.75,
):
    """Diffuse a physical neighbourhood of a conflicting bend only.

    Compute support once before any modification. Move in small checked
    increments. The signal travels over triangle edges, so a nearby parallel
    layer does not inherit even one vertex of motion by proximity.
    """
    if not (
        span > 0
        and 0 < source < full
        and 0 <= base < top
        and reach > 0
        and passes >= 1
        and limit > 0
    ):
        raise ValueError("Invalid curvature parameters")
    n = normals(v, t)
    g = average(t, len(v))
    k = iterations(v, t, span * influence)
    extra, keep, mass = unsupported(
        v,
        t,
        images,
        span,
        g,
        n,
        pitch=pitch,
        band=band,
        agreement=agreement,
        difference=difference,
    )
    wrong, protected, seen = smooth(g, np.column_stack([extra, keep, mass]), k).T
    mean = smooth(g, np.float32(n), iterations(v, t, span * radius))
    variation = 1.0 - np.minimum(1.0, np.linalg.norm(mean, axis=1))
    mismatch = ramp(source, full, wrong / np.maximum(0.35, seen))
    hold = ramp(0.012, 0.22, protected / np.maximum(0.5, seen))
    prior = mismatch * ramp(base, top, variation) * (1.0 - contact * hold)
    # A directly supported primary sheet should see only minimal diffusion.
    if guard:
        carrier = field_axis(v, t, 0.23 * span)
        prior *= 1.0 - guard * ramp(0.3, 0.84, carrier @ images[0].camera.R[2])
    vel = smooth(g, np.float32(prior), max(1, k // 3))
    if not vel.any():
        return np.zeros_like(v), dict(affected=0)
    count = iterations(v, t, span * reach)
    ref = np.float64(v)
    x = ref.copy()
    checks = []
    for _ in range(passes):
        n = normals(x, t)
        center = smooth(g, np.float32(x), count)
        wind = smooth(g, np.float32(n), count)
        contraction = center - x
        change = contraction - retain * smooth(g, np.float32(contraction), count)
        change += (
            wind
            * (inflate * reach * span * (1.0 - np.linalg.norm(wind, axis=1)))[:, None]
        )
        # Separate smoothing from tangential redistribution.
        change = (
            redistribute * change
            + (1.0 - redistribute) * n * scalar(change, n)[:, None]
        )
        change *= vel[:, None] / np.hypot(
            1.0, np.linalg.norm(change, axis=1)[:, None] / (limit * span)
        )
        x, record = safe(x, t, change)
        checks.append([record["orientation"], record["initialContacts"]])
    return x - ref, dict(
        affected=int((vel > 0.1).sum()), peak=float(vel.max()), checks=checks
    )
