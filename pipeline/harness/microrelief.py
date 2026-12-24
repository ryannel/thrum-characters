"""Paired, scale-aware portrait relief. All distances in millimetres.

Registration is deliberately low pass. Fine detail is evaluated separately,
so that a high correlation cannot be achieved by moving individual pores.
"""

import numpy as np
import cv2
from base import ramp
from harness.furrows import blur, lines, gradient_energy


def supported_warp(fixed, moving, pitch, spacing=2.4):
    """Return a smooth residual warp and a reversible-flow confidence field.

    Inputs are prealigned monochrome 8-bit intensities.  The smallest
    registration window is about 6 mm across. Use a blurred image to avoid
    matching noise with noise. Fade uncertain motion, including unrecovered
    round trips and the periphery, back to the prior.
    """
    if pitch <= 0 or spacing <= 0 or fixed.shape != moving.shape or fixed.ndim != 2:
        raise ValueError("Check registration scale and image pair")
    h, w = fixed.shape
    dy, dx = [max(2, round(q * pitch / spacing)) for q in (h, w)]
    y, x = np.mgrid[:dy, :dx]
    p = (
        np.stack([(x + 0.5) * w / dx - 0.5, (y + 0.5) * h / dy - 0.5], -1)
        .astype("f")
        .reshape(-1, 1, 2)
    )
    a, b = [blur(q, 0.52 / pitch).clip(0, 255).astype("u1") for q in (fixed, moving)]
    r = int(round(3 / pitch)) * 2 + 1
    args = dict(
        winSize=(r, r),
        maxLevel=2,
        minEigThreshold=0.000009,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 16, 0.003),
    )

    def track(a, b, p):
        u, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **args)
        u[ok[:, 0] == 0] = p[ok[:, 0] == 0]
        return u, ok

    q, v = track(a, b, p)
    p1, u = track(b, a, q)

    def norm2(d):
        return np.sum(d.reshape(-1, 2) ** 2, axis=1) * pitch**2

    c = (v * u).ravel() * np.exp(-norm2(p1 - p) / 0.32**2 - norm2(q - p) / 1.45**2)
    c = c.reshape(dy, dx)

    def up(t):
        return cv2.resize(blur(t, 0.75), (w, h), interpolation=cv2.INTER_CUBIC)

    confidence = up(c).clip(0, 1)
    f = up((q - p).reshape(dy, dx, 2) * c[:, :, None])
    f *= np.minimum(1.3, 1 / np.maximum(confidence, 0.12))[:, :, None]
    return np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=2).astype(
        "f"
    ) + f, confidence


def correlation(a, b, region):
    """Pearson's r for locations selected independently of the test band."""
    u, v = (x[region].astype("d") for x in (a, b))
    if u.size == 0:
        raise ValueError("Empty evaluation region")
    u -= u.mean()
    v -= v.mean()
    return float((u * v).mean() / max(1e-12, np.sqrt((u * u).mean() * (v * v).mean())))


def support(a, b, pitch):
    """Local positive cross-correlation with a noise floor, over 5 mm."""
    s = 1.5 / pitch

    def avg(x):
        return blur(x, s)

    u, v = a - avg(a), b - avg(b)
    return (
        avg(u * v) / np.sqrt((avg(u * u) + 0.002**2) * (avg(v * v) + 0.002**2))
    ).clip(0, 1)


def paired(a, b, pitch, eligible, flow):
    """Infer crease depth from aligned images, and reject isolated dark points.

    a = edited frontal portrait, b = original. Distinguish the locations
    reproducible in both views from the estimated strength of each fold.
    """
    if (
        a.shape != b.shape
        or a.ndim != 3
        or a.shape[-1] != 3
        or a.shape[:2] != eligible.shape
        or pitch <= 0
        or flow.shape != eligible.shape
    ):
        raise ValueError("Check pair and support dimensions")

    def contrast(x):
        value = np.log(np.maximum(x.astype("f"), 20)) @ np.array([0.56, 0.34, 0.1], "f")
        return blur(value, 0.12 / pitch) - blur(value, 0.52 / pitch)

    flow = np.asarray(flow, dtype="f")
    if not np.all((0 <= flow) & (flow <= 1)):
        raise ValueError("Check registration confidence")
    ca, cb = contrast(a), contrast(b)
    confidence = support(ca, cb, pitch) * (0.63 + 0.37 * flow)
    folds = []
    for im in (a, b):
        folds.append(lines(im, eligible, pitch, scales=(0.16, 0.27, 0.46), slope=0.35))
    # Depth is inferred. A groove needs support in the second view within
    # a fraction of a millimetre. Preserve just one crest position.
    first, second = folds

    def proximity(x):
        return blur(np.maximum(0, -x), 0.24 / pitch)

    agreement = ramp(0.00085, 0.008, proximity(second))
    weight = agreement * ramp(0.05, 0.46, confidence)
    groove = np.maximum(-first, 0) * weight
    ridge = blur(groove, 0.69 / pitch)
    height = (ridge - groove) * eligible
    return height.astype("f"), dict(
        primary=first,
        other=second,
        stable=confidence,
        agreement=weight,
        energy=gradient_energy(height, pitch),
    )
