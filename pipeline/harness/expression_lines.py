"""Neutral-relative crease evidence on a fixed facial material chart.

These are estimated signed heights. Crease location comes from the registered
photograph. Radius-to-depth gain is an artistic prior. No skin colour, RGB
shading or ambient occlusion enters the exported maps.
"""

import numpy as np
from scipy.interpolate import RBFInterpolator
import cv2
from base import ramp
from harness.furrows import lines, blur
from harness.cranial import LIP, EYE


def mapping(rest, posed, size, pitch, spacing=9):
    if (
        rest.shape != posed.shape
        or rest.shape[1] != 2
        or len(rest) < 468
        or pitch <= 0
        or not np.isfinite(rest + posed).all()
    ):
        raise ValueError("Check registered anchors")
    a, b = rest[:468], posed[:468]
    motion = b - a
    # The upper and lower inner edges separate during speech. Omit the
    # unresolved wet line when extending motion over visible cheek skin.
    ids = np.ones(len(a), bool)
    for side in LIP:
        ids[np.unique(side[2:])] = False
    delta = RBFInterpolator(a[ids], motion[ids], smoothing=(5.0 / pitch) ** 2)
    w, h = size
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype("f")
    small = cv2.resize(
        grid,
        ((w + spacing - 1) // spacing, (h + spacing - 1) // spacing),
        interpolation=cv2.INTER_LINEAR,
    )
    offset = delta(small.reshape(-1, 2)).reshape(small.shape).astype("f")
    uv = grid + cv2.resize(offset, size, interpolation=cv2.INTER_CUBIC)
    du, dv = [np.gradient(uv, axis=k) for k in (1, 0)]
    jac = du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0]
    return uv, jac


def support(points, size, pitch):
    w, h = size
    region = np.zeros((h, w), "u1")

    def polygon(tags, value):
        hull = cv2.convexHull(np.rint(points[tags]).astype("i"))
        cv2.fillConvexPoly(region, hull, value)

    polygon(np.arange(468), 1)
    for top, bottom, centre in EYE:
        polygon(top + bottom + [centre], 0)
    polygon([i for lips in LIP for ring in lips[:2] for i in ring], 0)
    polygon([49, 64, 98, 97, 2, 326, 327, 294, 279, 4], 0)
    dist = cv2.distanceTransform(region, cv2.DIST_L2, 5) * pitch
    return ramp(1.35, 4.6, dist).astype("f")


def detail(rgb, pts, pitch):
    dims = rgb.shape[1::-1]
    strength = support(pts, dims, pitch)
    raw = lines(
        rgb, strength > 0.03, pitch, scales=(0.19, 0.32, 0.50, 0.81, 1.24), slope=0.64
    )
    level = raw - blur(raw, 1.61 / pitch)
    return level * strength, strength


def estimate(rest, posed, first, second, pitch, stretch=0.5, gain=1.0):
    if gain < 0 or stretch < 0 or rest.shape != posed.shape:
        raise ValueError("Check gains or pose chart")
    size = rest.shape[1::-1]
    uv, jac = mapping(first, second, size, pitch)

    def remap(x):
        return cv2.remap(x.astype("f"), uv, None, cv2.INTER_LINEAR)

    base, origin = detail(rest, first, pitch)
    target, region = detail(posed, second, pitch)
    mapped = remap(target)
    # Discount existing grooves within ~0.6mm instead of subtracting
    # misregistered ridges one by one. Do not copy moles or painted lines.
    r = max(1, int(round(0.56 / pitch)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    known = cv2.dilate(np.maximum(-base, 0), kernel)
    response = ramp(0.004, 0.054, -mapped - 0.47 * known)
    response = np.clip(blur(response, 0.38 / pitch) * 2.1, 0.0, 1.0)
    keep = (
        np.minimum(origin, remap(region)) * ramp(0.22, 0.62, jac) * ramp(2.42, 1.8, jac)
    )
    value = mapped * response * keep * (1 + stretch * ramp(0.92, 0.56, jac))
    value -= blur(value, 1.31 / pitch) * keep
    value = blur(value, 0.099 / pitch)
    bound = 0.395
    out = bound * np.tanh(value * gain / bound)
    return out, dict(
        minimum=float(out.min()),
        maximum=float(out.max()),
        domain=int((keep > 0.5).sum()),
        area_mm2=float(np.sum(abs(out) > 0.045) * pitch**2),
        rms_um=float(np.sqrt(np.mean(out[keep > 0.5] ** 2)) * 1e3)
        if (keep > 0.5).any()
        else 0.0,
        inverted=int(((jac < 0) & (origin > 0.5)).sum()),
    )


def contrast_lines(first, second, rest, posed, pitch, gain=1.0, stretch=0.5):
    """Choose coherent *new* troughs at multiple physical widths.

    Compare in the reference material chart. For each width the principal
    direction of the Hessian is taken across the line. Reject isolated pits,
    chromatic marks and likely unilateral steps. Preserve the low shoulder
    each side of the groove. Height remains an explicit artistic prior.
    """
    size = first.shape[1::-1]
    uv, jac = mapping(rest, posed, size, pitch)

    def remap(x):
        return cv2.remap(x.astype("f"), uv, None, cv2.INTER_LINEAR)

    def luma(x):
        rgb = np.log(np.maximum(17.0, x.astype("f")))
        return rgb @ np.float32([0.52, 0.34, 0.14]), rgb[..., 0] - rgb[..., 1]

    a, _ = luma(first)
    b, chroma = luma(remap(second))
    h, w = a.shape
    support0 = support(rest, size, pitch)
    support1 = remap(support(posed, size, pitch))
    keep = np.minimum(support0, support1) * ramp(0.25, 0.55, jac) * ramp(2.4, 1.77, jac)
    ys, xs = np.indices((h, w), dtype="f")
    work = np.zeros_like(b)
    high = np.zeros_like(b)
    for radius in (0.25, 0.44, 0.74, 1.24, 2.1):
        sigma = radius / pitch
        x = blur(b, sigma)
        contrast = blur(x, 1.93 * sigma) - x
        prev = blur(a, sigma)
        old = np.maximum(blur(prev, 1.93 * sigma) - prev, 0.0)
        width = max(3, round(1.38 * sigma) * 2 + 1)
        old = cv2.dilate(old, np.ones((width, width), "u1"))
        colour = abs(blur(chroma, 2.21 * sigma) - blur(chroma, sigma))

        def second_order(i, j):
            return cv2.Sobel(x, cv2.CV_32F, i, j, scale=sigma**2 / 4)

        xx, yy, xy = second_order(2, 0), second_order(0, 2), second_order(1, 1)
        gap = np.sqrt((xx - yy) ** 2 + 4 * xy**2)
        ridge = 0.5 * (xx + yy + gap)
        along = 0.5 * (xx + yy - gap)
        theta = 0.5 * np.arctan2(2 * xy, xx - yy)
        dx, dy = np.cos(theta) * sigma, np.sin(theta) * sigma

        def at(im, i, j):
            return cv2.remap(
                im, xs + i, ys + j, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

        left = at(x, dx * 2.15, dy * 2.15) - x
        right = at(x, -dx * 2.15, -dy * 2.15) - x
        elongated = ramp(1.05, 0.25, abs(along) / np.maximum(0.001, ridge))
        trough = ramp(-0.26, 0.42, np.minimum(left, right) / np.maximum(0.005, ridge))
        evidence = ramp(0.004, 0.033, ridge) * ramp(0.006, 0.043, contrast - 0.58 * old)
        evidence *= ramp(1.0, 0.37, colour / np.maximum(0.018, contrast))
        strength = elongated * trough * evidence * keep
        linked = 0.46 * strength + 0.27 * (
            at(strength, -1.7 * dy, 1.7 * dx) + at(strength, 1.7 * dy, -1.7 * dx)
        )
        deep = (
            radius
            * 1.24
            * linked
            * np.tanh(np.maximum(contrast - 0.43 * old, 0.0) / 0.114)
        )
        deep = blur(deep, sigma * 0.6)
        work = np.maximum(work, deep)
        high = np.maximum(high, blur(deep, 1.76 * sigma) * 0.86)
    value = (high - work) * keep * (1.0 + stretch * ramp(0.96, 0.54, jac))
    value -= blur(value, 2.74 / pitch) * keep
    value = blur(value, 0.109 / pitch)
    out = 0.731 * np.tanh(gain * value / 0.731)
    return out, dict(
        minimum=float(out.min()),
        maximum=float(out.max()),
        domain=int((keep > 0.5).sum()),
        area_mm2=float(np.sum(abs(out) > 0.045) * pitch**2),
        rms_um=float(np.sqrt(np.mean(out[keep > 0.5] ** 2)) * 1e3)
        if (keep > 0.5).any()
        else 0.0,
        inverted=int(((jac < 0) & (support0 > 0.5)).sum()),
    )


def consensus(fields, pitch, envelope=0.92):
    """Discount a trough that recurs even on unrelated actions.

    Only compare fields from the same material chart. Blurring the local
    evidence handles a shift of the line by a few camera pixels.
    """
    if (
        fields.ndim != 3
        or len(fields) < 3
        or not np.isfinite(fields).all()
        or pitch <= 0
        or not 0 <= envelope <= 1.0
    ):
        raise ValueError("Check pose bank")
    data = fields.astype("f")
    signal = np.stack(
        [np.sqrt(np.maximum(0.0, blur(x * x, 1.08 / pitch))) for x in data]
    )
    typical = np.sort(signal, axis=0)[-3]
    ratio = typical[None] / np.maximum(signal, 0.001)
    suppress = ramp(0.009, 0.039, typical)[None] * ramp(0.245, 0.78, ratio)
    result = data * (1.0 - envelope * suppress)
    return result
