"""Measured and estimated layers for a Krea portrait.

Keep the full native image for generation and normals. The review plate
and approximate colour layer are separate, derived, private views.
"""

import cv2
import numpy as np
from PIL import Image
from krea_atlas import camera_map
from krea_pigment import anatomy, remove_strands
from krea_camera import HOME, CAMERAS
from krea_series import smooth, OUT
from krea_consistency import silhouette

# These fallbacks are in the normalized 1280 by 1600 portrait grid.
# Only visible features are protected. The head profile and the underside
# are checked separately at native resolution after a generation.
FALLBACK = {
    "front": [
        (495, 805, 88, 41, 0),
        (804, 805, 88, 41, 0),
        (667, 984, 97, 46, 0),
        (660, 1114, 159, 67, 0),
    ],
    "quarter": [
        (284, 824, 54, 39, 0),
        (510, 810, 82, 42, 0),
        (295, 1011, 93, 51, 0),
        (381, 1136, 145, 73, 0),
    ],
    "rightquarter": [
        (779, 808, 82, 42, 0),
        (992, 815, 58, 43, 0),
        (980, 1001, 90, 52, 0),
        (907, 1130, 149, 72, 0),
    ],
    "profile": [(254, 820, 48, 38, 0), (166, 995, 68, 35, 0), (196, 1125, 73, 79, 0)],
    "right": [(1005, 818, 48, 38, 0), (1141, 991, 61, 38, 0), (1084, 1128, 78, 79, 0)],
    "lowleft": [
        (470, 518, 93, 49, -29),
        (251, 704, 51, 67, -25),
        (289, 661, 91, 67, 29),
        (382, 767, 148, 71, -23),
    ],
    "lowright": [
        (792, 505, 93, 52, 28),
        (1019, 710, 51, 67, 28),
        (975, 659, 91, 67, -29),
        (924, 751, 150, 68, 23),
    ],
}


def features(v, rgb, *, manual=None):
    if manual is not None:
        return manual
    terms = FALLBACK.get(v, [])
    if v in ("front", "quarter", "rightquarter"):
        pts = anatomy(rgb)
        if pts is not None:
            pts = pts * (1280 / rgb.shape[1])
            terms = []
            for ids, pad in [
                ([33, 133, 159, 145, 468], (21, 27)),
                ([362, 263, 386, 374, 473], (21, 27)),
                ([98, 327, 2, 4, 94], (20, 22)),
                ([61, 291, 0, 17, 13, 14], (29, 30)),
            ]:
                p = pts[ids]
                a, b = (p.max(0) + p.min(0)) * 0.5
                dx, dy = (p.max(0) - p.min(0)) * 0.5 + pad
                terms.append(tuple(round(float(z), 2) for z in (a, b, dx, dy, 0)))
    return terms


def screen(size, terms):
    h, w = size
    y, x = np.indices((h, w), dtype="f")
    y = (y + 0.5) * 1280 / w - 0.5
    x = (x + 0.5) * 1280 / w - 0.5
    masks = np.zeros((3, h, w), np.float32)
    for i, (cx, cy, a, b, turn) in enumerate(terms):
        angle = np.float32(np.deg2rad(turn))
        u = ((x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)) / a
        t = ((y - cy) * np.cos(angle) - (x - cx) * np.sin(angle)) / b
        slot = max(0, i - len(terms) + 3)
        f = smooth((1.44 - u * u - t * t) / 0.98)
        masks[slot] = np.maximum(masks[slot], f)
    return masks


def box(rgb, span):
    return cv2.blur(cv2.blur(rgb, (span, span)), (span, span))


def colour(v, rgb, *, fit=True, manual=None, estimated=True):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or v not in CAMERAS:
        raise ValueError("Check capture")
    h, w = rgb.shape[:2]
    k = w / 1280
    if w * 5 != h * 4:
        raise ValueError("Check native aspect")
    terms = features(v, rgb, manual=manual)
    eyes, nose, mouth = screen((h, w), terms)
    original = rgb.astype("f")
    # Keep blue or cool catchlights in the eyes out of the costume selection.
    suit = smooth((original[:, :, 2] - original[:, :, 0] - 6) / 31)
    suit *= 1.0 - eyes
    suit = cv2.morphologyEx(suit, cv2.MORPH_OPEN, np.ones((7, 7), "uint8"))
    core = silhouette(rgb)
    # Pale sclera can have the chroma of the light grey backdrop. Fill only
    # enclosed holes. Expanding an entire eye ellipse can cross the outline.
    _, voids = cv2.connectedComponents(np.uint8(~core))
    border = np.unique(np.r_[voids[0], voids[-1], voids[:, 0], voids[:, -1]])
    core |= (eyes > 0.01) & ~np.isin(voids, border)
    matte = cv2.GaussianBlur(core.astype("f"), (0, 0), max(1.0, 0.98 * k))
    # Restrict the material estimate to exposed skin. Apertures retain deep
    # local contrast in both previews, with a continuous fade to nearby skin.
    feature = np.maximum(np.maximum(eyes, mouth), nose)
    skin = matte * (1 - suit)
    samples = skin * smooth((original[:, :, 0] - 60.0) / 74.0) * (1 - 0.82 * feature)

    def mean(span):
        radius = round(span * k * 0.5) * 2 + 1
        den = box(samples, radius)
        return box(original * samples[:, :, None], radius) / np.maximum(
            0.008, den[:, :, None]
        ), den

    local, d = mean(11)
    broad, den = mean(73)
    med = cv2.resize(
        cv2.medianBlur(
            cv2.resize(rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA), 9
        ),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )
    central = med.astype("f")
    detail = original - central
    coherence = smooth((den - 0.12) / 0.5) * smooth((d - 0.08) / 0.42)
    # Restrain freshly invented dark spots outside the observed openings.
    fine = original - local
    contrast = np.clip(central - broad, -29.0, 26.0)
    ink = np.clip(fine, -18.0, 15.0)
    ink *= 1.0 - 0.78 * smooth((-detail[:, :, 1] - 2.0) / 11.0)[:, :, None]
    tex, source, coverage = camera_map(v, w, fit=fit)
    coverage *= skin * (1 - feature) * coherence
    if not estimated:
        coverage *= source
    signal = np.float32([0.93, 1.0, 1.04]) * tex[:, :, None] * coverage[:, :, None]
    detail = (ink * (0.55 - 0.38 * coverage[:, :, None]) + signal) * coherence[
        :, :, None
    ]
    delta = np.clip(broad[:, :, 0] - broad[:, :, 1] - 38, -10.0, 14.0) * coherence
    tone = np.float32([210, 172, 153]) + delta[:, :, None] * np.float32(
        [0.35, -0.28, -0.38]
    )
    # Keep pigmentation legible in the technical preview while removing
    # gradients and retaining a sense of shape in the separate soft view.
    matte_skin = tone + detail + contrast * 0.105 * coherence[:, :, None]
    soft_skin = (
        tone
        + detail
        + contrast * 0.37 * coherence[:, :, None]
        + (central - tone) * 0.24
    )
    # Blue fabric never contributes to a skin texture.
    soft_suit = np.float32([32, 71, 134]) * 0.7 + original * 0.3
    representative = np.float32([32, 71, 134]) + 0.18 * np.clip(fine, -15.0, 15.0)

    def render(base, cloth, power):
        high = np.maximum.reduce([eyes, mouth * 0.87, nose * 0.63]) * skin
        gate = eyes + np.maximum(0.0, high - eyes) * power
        # Keep critical pixels at the pupil, lip closure and nostril intact.
        dark = smooth((131.0 - original[:, :, 1]) / 82.0)
        gate = np.minimum(1.0, gate + (1.0 - gate) * dark * feature)
        img = base + (original - base) * gate[:, :, None]
        img += (cloth - img) * suit[:, :, None]
        return np.uint8(np.clip(180 + (img - 180) * matte[:, :, None] + 0.5, 0, 255))

    review = render(soft_skin, soft_suit, 1.0)
    colour = render(matte_skin, representative, 0.77)
    return dict(
        soft=review,
        colour=colour,
        original=np.uint8(np.clip(coverage * source * 255 + 0.5, 0, 255)),
        synthetic=np.uint8(np.clip(coverage * (1 - source) * 255 + 0.5, 0, 255)),
        protection=np.uint8(np.clip(feature * 255 + 0.5, 0, 255)),
    ), terms


def trial(v, name=None):
    photo = name or "detail" + v
    with Image.open(HOME / (photo + ".png")) as im:
        rgb = np.array(im.convert("RGB"))
    if name is None:
        rgb, _ = remove_strands(v, rgb)
    layers, terms = colour(v, rgb, fit=False)
    print(v, terms, flush=True)
    for layer, r in layers.items():
        Image.fromarray(r).save(OUT / ("try" + layer + v + ".png"), compress_level=2)


if __name__ == "__main__":
    for v in ("front", "quarter", "profile", "lowleft", "topright"):
        trial(v)
