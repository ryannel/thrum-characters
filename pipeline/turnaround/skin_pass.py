"""Prepare a single model input from one approved ungroomed colour atlas.

This is a fixed-grid colour operation before either map exists. The original
sheet and the derived map input have separate SHA-256s. No fitted camera,
geometry, depth or normal is available to this stage.
"""

import cv2
import numpy as np
from base import ramp

# Landmarks bound the cosmetic clean-up. The merge has no access to them.
LIDS = (
    (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
    (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466),
)
RIDGES = ((70, 63, 105, 66, 107, 55, 65, 52, 53, 46), (300, 293, 334, 296, 336, 285, 282, 283, 276))


def smooth(x, width):
    return cv2.GaussianBlur(x, (0, 0), max(0.5, width))


def color_field(rgb, skin, sigma, prior=None):
    # Use a coarser grid only for the low frequency pigment estimate.
    stride = max(1, int(sigma * 0.25))
    shape = rgb.shape[1::-1]
    sub = tuple(max(1, int(n // stride)) for n in shape)
    mass = cv2.resize(skin, sub, interpolation=cv2.INTER_AREA)
    u = cv2.resize(rgb * skin[:, :, None], sub, interpolation=cv2.INTER_AREA)
    den = smooth(mass, sigma / stride)[:, :, None]
    num = smooth(u, sigma / stride)
    if prior is not None:
        # A missing donor must never create a ring around an isolated patch.
        num += np.float32(prior) * 0.05
        den += 0.05
    data = num / np.maximum(den, 1.0e-6)
    return cv2.resize(data, shape, interpolation=cv2.INTER_LINEAR)


def oval(shape, points):
    return cv2.fillConvexPoly(
        np.zeros(shape, "uint8"), cv2.convexHull(np.rint(points).astype("i")), 1
    )


def eye_regions(shape, points, span):
    """Soft support measured in units of the eye opening, never fixed pixels."""
    edge = np.zeros(shape, "f")
    ridge = np.zeros(shape, "f")
    core = np.zeros(shape, "f")
    if points is None:
        return edge, ridge, core
    for lid_ids, arc_ids in zip(LIDS, RIDGES):
        lid = points[list(lid_ids)]
        arc = points[list(arc_ids)]
        width = np.linalg.norm(lid[0] - lid[8])
        if width < 0.17 * span:
            continue
        region = oval(shape, lid)
        outer = cv2.distanceTransform(1 - region, cv2.DIST_L2, 5)
        inner = cv2.distanceTransform(region, cv2.DIST_L2, 5)
        edge = np.maximum(
            edge,
            (1 - ramp(0.16 * span, 0.28 * span, outer))
            * (1 - ramp(0.03 * span, 0.095 * span, inner)),
        )
        core = np.maximum(core, ramp(0.02 * span, 0.08 * span, inner))
        # The detector gravitates towards the orbital crease on bare skin.
        # Cover the full interval to the neighbouring forehead.
        up = np.vstack((arc, arc + [0, -0.52 * span]))
        dist = cv2.distanceTransform(1 - oval(shape, up), cv2.DIST_L2, 5)
        capture = (1 - ramp(0.05 * span, 0.34 * span, dist)) * ramp(0.15 * span, 0.36 * span, outer)
        ridge = np.maximum(ridge, capture)
    return edge, ridge, core


def along_rim(rgb, zones, span):
    """Suppress residual lines crossing a longer contour at the eyelid.

    Individual strokes can dominate a fine-scale structure tensor. Estimate
    the contour on a coarser scale, then average the middle samples across
    each short stroke, along the sustained edge. Preserve the eye interior.
    """
    y, x = np.nonzero(zones > 0)
    if not len(y):
        return rgb
    s = max(1.0, span * 0.009)
    l = smooth(rgb[:, :, 1], 2.2 * s)
    v, u = np.gradient(l)
    phase = 0.5 * np.arctan2(smooth(2 * u * v, 4.0 * s), smooth(u * u - v * v, 4.0 * s))
    tx, ty = np.sin(phase[y, x]), -np.cos(phase[y, x])
    result = rgb.copy()
    for start in range(0, len(y), 16000):
        a = slice(start, start + 16000)
        width = s * np.linspace(-7.0, 7.0, 19, dtype="f")[:, None]
        samples = cv2.remap(
            rgb,
            np.float32(x[a]) + tx[a] * width,
            np.float32(y[a]) + ty[a] * width,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        # Discard dark outliers more readily than highlights.
        result[y[a], x[a]] = np.sort(samples, axis=0)[6:-3].mean(axis=0)
    return rgb + (result - rgb) * zones[:, :, None]


def fibre_pass(crop, edge, ridge, span, rim=None):
    """Close only fine dark lines. Retain the larger, shared eyelid edge."""
    s = max(1.0, span * 0.008)
    radius = max(1, round(2.1 * s))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    closed = cv2.morphologyEx(crop, cv2.MORPH_CLOSE, kernel)
    # Estimate the deficit normal to each surviving contour using two
    # widths. A crease continuing well beyond a hair width keeps its shape.
    half = max(1, round(0.48 * radius))
    fine = cv2.morphologyEx(
        crop, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * half + 1,) * 2)
    )
    # Thin dark strokes near the lids can cross the silhouette. They
    # must return to the background instead of becoming surface samples.
    dark = np.max(closed.astype("f") - crop, axis=2)
    fringe = ramp(220, 249, np.min(closed, axis=2).astype("f"))
    intensity = smooth(dark, 2.5 * s)
    fine_dark = np.max(fine.astype("f") - crop, axis=2)
    narrow = ramp(1.0, 7.0, fine_dark) * ramp(1.0, 4.0, intensity)
    fill = 0.18 + 0.82 * np.maximum(narrow, ramp(7.0, 20.0, dark))
    drawn = (
        crop
        + (0.81 * (fine.astype("f") - crop) + 0.19 * (closed.astype("f") - crop)) * fill[:, :, None]
    )
    # Estimate the tangent of the persistent contour across several
    # candidate line widths. Take a trimmed average along that tangent
    # instead of blurring across the lid or iris.
    j, i = np.nonzero((edge > 0) | (ridge > 0))
    y, x = np.float32(j), np.float32(i)
    l = smooth(drawn[:, :, 1], 1.3 * s)
    v, u = np.gradient(l)
    theta = 0.5 * np.arctan2(smooth(2 * u * v, s * 2.7), smooth(u * u - v * v, s * 2.7))
    tx, ty = np.sin(theta[j, i]), -np.cos(theta[j, i])
    guide = drawn.copy()
    for start in range(0, len(j), 24000):
        a = slice(start, start + 24000)
        stride = np.float32(s * np.linspace(-2.6, 2.6, 11))[:, None]
        samples = cv2.remap(
            drawn,
            x[a] + tx[a] * stride,
            y[a] + ty[a] * stride,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        guide[j[a], i[a]] = np.mean(np.sort(samples, axis=0)[2:-2], axis=0)
    # Let true skin texture through in regions with no dark fibres.
    # Retain sharpness along supported gradients and limit transferred
    # microcontrast to that of skin, even where individual lashes were dark.
    small = crop.astype("f") - smooth(crop, max(0.8, 0.58 * s))
    detail = guide - smooth(guide, 1.30 * s)
    guide += (
        0.38 * detail
        + np.clip(small, -2.8, 2.8) * (1.0 - 0.86 * ramp(2.0, 9.0, intensity))[:, :, None]
    )
    # Photometric differences across a real edge should survive. Only
    # treat locally thin strands on an otherwise smooth surface as noise.
    strength = np.maximum(edge, ridge * 0.8) * (0.08 + 0.92 * ramp(0.0, 2.8, intensity))
    detail = guide.astype("f") - crop
    out = crop + detail * strength[:, :, None]
    if rim is not None:
        out = along_rim(out, rim, span)
    white = fringe * edge
    out += (255.0 - out) * white[:, :, None]
    return out


def process(rgb, points):
    """Return one registered RGB cell and counts for the review log."""
    # Conservative nominal sampling scale also available in the polar views.
    inside = np.min(rgb, axis=2) < 230
    if not inside.any():
        return rgb.copy(), dict(changed=0)
    y, x = np.nonzero(inside)
    span = float(max(5.0, (y.max() - y.min()) * 0.105))
    if points is not None:
        sizes = [np.linalg.norm(points[j[0]] - points[j[8]]) for j in LIDS]
        span = float(np.clip(max(sizes), span * 0.72, span * 1.35))
    # Process a single sensor independently. No colour is carried over from
    # any other view or borrowed from another generation.
    original = rgb
    a, _, c = rgb.astype("f").transpose(2, 0, 1)
    warm = (a - c) / np.maximum(48.0, a)
    area = inside & (warm > 0) & (a > 50)
    if not area.any():
        return rgb.copy(), dict(changed=0)
    reference = np.median(rgb[area], axis=0).astype("f")
    refwarm = float(np.median(warm[area]))
    skin = (
        np.float32(inside)
        * ramp(0.26, 0.64, warm / max(refwarm, 0.02))
        * ramp(0.24, 0.56, a / reference[0])
    )
    edge, ridge, core = eye_regions(inside.shape, points, span)
    # Catch clusters of unsupported dark, hair-width lines even on a
    # profile or overhead view with no reliable facial landmarks.
    radius = max(1, int(round(0.012 * span)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    thin = cv2.morphologyEx(rgb[:, :, 1], cv2.MORPH_BLACKHAT, k).astype("f")
    dark = smooth(np.clip(thin - 8.0, 0.0, 24.0), 0.028 * span)
    # Close small spaces between neighbouring fibres so short fragments
    # do not survive just outside the detector's support.
    cluster = cv2.dilate(dark, np.ones((max(3, int(0.27 * span)),) * 2, "uint8"))
    extra = smooth(ramp(1.45, 3.8, cluster), 0.042 * span)
    rim = np.zeros_like(core)
    iris = np.zeros_like(core)
    if points is not None:
        for ids, center in zip(LIDS, (468, 473)):
            lid = points[list(ids)]
            if np.linalg.norm(lid[0] - lid[8]) < 0.17 * span:
                continue
            zone = oval(inside.shape, lid)
            dist = cv2.distanceTransform(1 - zone, cv2.DIST_L2, 5)
            rim = np.maximum(rim, 1 - ramp(0.13 * span, 0.34 * span, dist))
            if len(points) > center + 4 and np.linalg.norm(lid[0] - lid[8]) > 0.7 * span:
                p = points[center]
                rad = np.linalg.norm(points[center + 1 : center + 5] - p, axis=1).mean()
                yy, xx = np.ogrid[: inside.shape[0], : inside.shape[1]]
                rr = ((xx - p[0]) ** 2 + (yy - p[1]) ** 2) ** 0.5
                # A pole view or a closed lid can put the estimated
                # pupil directly on the lashes. Trust only parts well
                # inside an open eye with a dark iris and no fine lines.
                pupil = (1 - ramp(0.60 * rad, 1.04 * rad, rr)).astype("f")
                inner = cv2.distanceTransform(zone, cv2.DIST_L2, 5)
                white = np.percentile(rgb[:, :, 1][zone > 0], 90) if zone.any() else 0
                clear = float(np.clip((white / max(reference[1], 1.0) - 0.67) / 0.33, 0.0, 1.0))
                iris = np.maximum(iris, pupil * ramp(0.043 * span, 0.112 * span, inner) * clear)
        # Protect iris texture, use the same test on both sides of the
        # eyelid boundary. Outside, leave pores and lips intact.
        # Extend only over measured clusters beyond the lids. A profile
        # and a pole can displace the landmark by most of an eye width.
        near = smooth(
            cv2.dilate(np.maximum(edge, core), np.ones((int(0.94 * span),) * 2, "uint8")),
            0.05 * span,
        )
        extra = np.maximum(extra, smooth(ramp(0.30, 1.3, cluster), 0.036 * span)) * near
        restored = iris * (1 - ramp(1.7, 4.0, dark))
        lines = np.maximum(np.maximum(edge, rim), extra) * (1.0 - restored)
        rim = np.maximum(rim, extra) * (1.0 - restored)
    else:
        lines = extra
        rim = extra
    # Prefer the original outside actual strands. Do not spread the
    # longer averaging window across unrelated adjacent skin.
    rim *= 0.06 + 0.94 * ramp(0.12, 0.72, smooth(dark, 0.019 * span))
    rim = smooth(rim, span * 0.009)
    out = rgb.astype("f")
    if lines.any():
        iy, ix = np.nonzero((lines > 0) | (ridge > 0))
        pad = int(span * 0.12)
        box = np.s_[
            max(0, iy.min() - pad) : iy.max() + 1 + pad, max(0, ix.min() - pad) : ix.max() + 1 + pad
        ]
        out[box] = fibre_pass(rgb[box], lines[box], ridge[box], span, rim[box])
    # Estimate every subsequent residual from the de-haired pixels.
    # Subtracting high frequencies from the original would reintroduce
    # each removed line as a bright inverse impression.
    # Bright stray fibres in dark openings invert the contrast of
    # a lash on skin. Bound that correction to locally dark interiors.
    cavities = 1.0 - ramp(0.32, 0.63, np.mean(out, axis=2) / max(float(reference[1]), 1.0))
    if (cavities > 0).any():
        kr = 2 * radius + 1
        opened = cv2.morphologyEx(
            out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kr * 2 + 1,) * 2)
        )
        shift = (out - opened) * cavities[:, :, None] * (1.0 - core)[:, :, None]
        out -= np.maximum(shift - 0.6, 0)
        cavity_weight = smooth(cavities * (1 - core), 0.011 * span)
        out += (smooth(out, span * 0.008) - out) * cavity_weight[:, :, None]
    rgb = np.uint8(np.rint(np.clip(out, 0, 255)))
    skin = (skin * (1.0 - lines) + smooth(skin, 0.028 * span) * lines) * inside
    light = np.mean(out, axis=2)
    base = color_field(out, skin, span * 0.082)
    chroma = (base[:, :, 0] - base[:, :, 2]) / np.maximum(48.0, base[:, :, 0])
    # Infer a local pigment baseline from warm, directly adjacent exposed
    # skin. Exclude dark features, the brow band and all eye interiors.
    candidates = (
        skin
        * ramp(0.94, 1.05, chroma / max(0.02, refwarm))
        * ramp(0.89, 1.15, base[:, :, 0] / reference[0])
    )
    candidates *= (1 - core) * (1 - edge) * (1 - ridge)
    ambient = color_field(out, candidates, span * 0.58, prior=reference)
    target = ambient[:, :, 0]
    healthy = ramp(0.43, 0.75, target / reference[0]) * skin
    strength = ramp(0.015, 0.115, 1.0 - chroma / max(0.02, refwarm))
    fade = healthy * (1.0 - core)
    # Pale bands in skin previously covered by brows have both lower
    # saturation and a positive lightness residual.
    lift = (base[:, :, 1] - ambient[:, :, 1]) / np.maximum(1.0, ambient[:, :, 1])
    tone = ridge * fade * ramp(-0.04, 0.045, lift)
    delta = ambient - base
    tone = smooth(tone, span * 0.071)
    out += delta * (tone * 0.90)[:, :, None]
    # Dark, desaturated regions with a dense field of small marks are
    # inconsistent with the adjacent bare skin. Protect the eye and lips.
    density = color_field(
        np.abs(rgb.astype("f") - smooth(rgb, max(1.0, span * 0.009))), skin, span * 0.063
    )[:, :, 1]
    reference_contrast = max(
        1.0, float(np.median(density[candidates > 0.4])) if (candidates > 0.4).any() else 1.0
    )
    dots = ramp(0.94, 1.72, density / reference_contrast)
    beard = fade * (1.0 - edge) * (1.0 - ridge) * (1.0 - core)
    suppress = ramp(0.84, 1.52, density / reference_contrast)
    dark = ramp(0.025, 0.16, (target - base[:, :, 0]) / np.maximum(target, 1.0))
    beard *= np.maximum(
        strength * dark, suppress * dark * ramp(-0.05, 0.08, 1.0 - chroma / max(0.02, refwarm))
    )
    beard *= ramp(0.38, 0.74, light / max(float(reference[1]), 1.0))
    beard *= ramp(-0.03, 0.10, (base[:, :, 1] - base[:, :, 2]) / np.maximum(base[:, :, 0], 1.0))
    low = smooth(rgb, max(1.0, span * 0.0065))
    mark = beard * np.maximum(dots, strength * 0.65)
    spread = color_field(np.repeat(mark[:, :, None], 3, axis=2), skin, span * 0.25)[:, :, 0]
    broad = ramp(0.032, 0.21, spread)
    influence = np.maximum(broad, ramp(0.03, 0.61, smooth(beard, span * 0.074)))
    exposure = smooth(light, span * 0.025)
    influence *= (
        fade
        * ramp(0.25, 0.8, exposure / max(float(reference[1]), 1.0))
        * (1.0 - edge)
        * (1.0 - ridge)
    )
    # Keep red and neutral areas (lips and sclera) out of pigment correction.
    pigment = (base[:, :, 1] - base[:, :, 2]) / np.maximum(base[:, :, 0], 1.0)
    influence *= ramp(0.005, 0.145, pigment)
    influence = smooth(influence, span * 0.032) * ramp(0.15, 0.55, skin) * (1.0 - extra * 0.87)
    high = rgb.astype("f") - low
    keep = np.minimum(1.0, (reference_contrast * 0.83) / np.maximum(density, 0.01))
    # Retain grain where its strength is consistent with adjacent skin.
    detail = high * (1.0 - keep[:, :, None])
    mid = low.astype("f") - base
    blend = 1.0 - ramp(0.06, 0.19, np.abs(mid[:, :, 1]) / np.maximum(1.0, base[:, :, 1]))
    blend = smooth(blend, span * 0.018)
    # The low band is a pigmentation correction only. Keep folds, lips
    # and depressions where a shadow is supported by a broad gradient.
    relative = delta / np.maximum(base, 1.0)
    neutral = np.mean(relative, axis=2, keepdims=True)
    shift = (relative - 0.48 * neutral) * base
    shift = smooth(shift, span * 0.05)
    attenuate = np.maximum(dots, ramp(0.015, 0.09, 1.0 - chroma / max(0.02, refwarm)))
    # Fill dark isolated follicle marks while preserving sustained edges.
    raw = cv2.morphologyEx(rgb, cv2.MORPH_CLOSE, k).astype("f") - rgb
    speckle = ramp(0.55, 0.88, strength + dark * 0.4)
    out += influence[:, :, None] * (shift - detail - 0.60 * (blend * attenuate)[:, :, None] * mid)
    # A thin dark line superimposed on already exposed pigment is
    # measured relative to nearby fine contrast in the same colour cell.
    line = np.maximum(raw[:, :, 1], raw[:, :, 0])
    micromask = ramp(4.0 * reference_contrast, 9.0 * reference_contrast, line)
    inside_skin = healthy * (1.0 - core) * (1.0 - edge) * ramp(0.44, 0.8, light / reference[1])
    out += (
        np.clip(raw - 1.6, 0, 46)
        * (
            np.maximum(0.55 * speckle, 0.92 * micromask)
            * (1.0 - 0.84 * influence)
            * inside_skin
            * (1.0 - lines)
        )[:, :, None]
    )
    # Hair shadow both desaturates and cools skin. Estimate that missing
    # chroma on a larger neighbourhood without copying exposure or texture.
    exposed = float(np.percentile(warm[area], 67))
    rel = chroma / max(exposed, 0.01)
    veil = (1.0 - ramp(0.82, 0.99, rel)) * ramp(0.32, 0.68, rel)
    veil *= (
        ramp(0.51, 0.81, base[:, :, 0] / reference[0]) * (1.0 - core) * (1.0 - edge) * (1.0 - ridge)
    )
    gain = smooth(veil, span * 0.055) * skin * (1.0 - extra * 0.85)
    error = np.clip((exposed - chroma) * base[:, :, 0], 0.0, 0.22 * reference[0])
    out += (gain * error)[:, :, None] * np.float32([0.55, -0.03, -0.43])
    # Compare remaining broad chroma to skin in the same neighbourhood.
    # A desaturated field of small marks leaves a blue-grey beard shadow.
    # Correct its colour, preserving any sustained change in lightness.
    deficit = np.clip(
        (ambient[:, :, 0] - ambient[:, :, 2]) - (out[:, :, 0] - out[:, :, 2]),
        0,
        0.25 * reference[0],
    )
    field = smooth(deficit, span * 0.061) * influence
    out += field[:, :, None] * np.float32([0.67, 0.07, -0.24])
    # A thin line straddling several local masks can leave a residual
    # crossing the rim after the pigment pass. Recheck the *output* along
    # the long contour, excluding pores and the protected pupil.
    if lines.any():
        mag = np.abs(out[box][:, :, 1] - smooth(out[box][:, :, 1], 0.009 * span))
        weight = rim[box] * ramp(0.42, 1.56, smooth(mag, 0.018 * span))
        out[box] = along_rim(out[box], weight, span)
    result = np.uint8(np.rint(np.clip(out, 0, 255)))
    return result, dict(
        span=span,
        changed=int(np.any(result != original, axis=2).sum()),
        edges=int((edge > 0.5).sum()),
        brow=int((tone > 0.5).sum()),
        stubble=int((beard > 0.5).sum()),
        median=reference.tolist(),
        contrast=reference_contrast,
    )
