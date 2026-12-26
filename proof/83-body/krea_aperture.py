"""Evaluate the camera-space size of the original eyes. Plan Krea conditioning trials."""

import numpy as np
from PIL import Image
from krea_face import face_input, smooth
from krea_review import HOME, TARGET, bank, digest
from krea_portrait import edit
from krea_camera import save
from krea_series import native, OUT
from h3 import PORTRAIT
from capture_light import landmarks

# Trace the visible tear ducts and the borders between sclera and lid, in the
# levelled portrait. The pupil and inner edge of the iris remain unmasked.
EDGES = [
    (
        [
            (41, 63.5),
            (47, 60.9),
            (55, 54.8),
            (65, 47.5),
            (77, 41),
            (89, 38.4),
            (100, 38.8),
            (110, 40),
            (123, 44),
            (136, 51),
            (145, 58),
            (154, 63),
            (156, 66),
        ],
        [
            (41, 63.5),
            (50, 65.6),
            (64, 70.5),
            (76, 73.2),
            (91, 74),
            (107, 73),
            (123, 70),
            (139, 66.4),
            (149, 66.5),
            (156, 66),
        ],
    ),
    (
        [
            (276, 66),
            (281, 61.3),
            (294, 52),
            (305, 44.5),
            (319, 38.6),
            (334, 37.4),
            (346, 38.7),
            (359, 44.7),
            (372, 53.8),
            (382, 60.4),
            (389, 62.9),
        ],
        [
            (276, 66),
            (280, 68),
            (293, 66.8),
            (311, 70),
            (327, 72.7),
            (345, 73.6),
            (356, 72.8),
            (372, 69),
            (386, 64),
            (389, 62.9),
        ],
    ),
]


def curve(i):
    return tuple(np.array(p, dtype=float) for p in EDGES[i])


def portrait():
    if digest(TARGET) != PORTRAIT:
        raise ValueError("Check Ciara input")
    raw = face_input(lid_curve=curve)
    if not np.isfinite(raw).all():
        raise ValueError("Invalid lid mask")
    return np.uint8(np.clip(raw + 0.5, 0, 255))


def proportions(a):
    lm = np.asarray(landmarks(np.array(a)))
    if lm.shape != (478, 2):
        return None

    def d(first, second):
        return np.linalg.norm(lm[first] - lm[second])

    ipd = d(468, 473)

    def span(pairs):
        return np.round([d(i, j) * 240 / ipd for i, j in pairs], 2).tolist()

    return dict(
        pupilDistance=round(float(ipd), 2),
        opening=span([(159, 145), (386, 374)]),
        width=span([(33, 133), (362, 263)]),
        mouthNoseJaw=span([(61, 291), (98, 327), (4, 152)]),
    )


def study(names):
    OUT.mkdir(exist_ok=True)
    stats = {}
    for n in names:
        with Image.open(HOME / (n + ".png")) as im:
            if im.size == (5632, 8448):
                im = im.crop(native("front"))
            stats[n] = proportions(im.convert("RGB"))
        print(n, stats[n], flush=True)
    return stats


def plan():
    head = portrait()
    # Protect the captured centre and let Krea draw the annulus around the eye.
    # A second condition compensates for the shrinkage of the first decoder
    # only along the lid. Both are guides, never independent observations.
    import cv2
    from scipy.interpolate import PchipInterpolator

    y, x = np.indices(head.shape[:2], dtype="f")
    adjust = np.zeros_like(y)
    for i in [0, 1]:
        upper, lower = curve(i)
        u = np.clip(x - 300, upper[0, 0], upper[-1, 0])
        a = PchipInterpolator(*upper.T)(u) + 550
        b = PchipInterpolator(*lower.T)(u) + 550
        mid = (a + b) * 0.5
        span = np.maximum(0, (b - a) * 0.5)
        taper = smooth(span / 16) * smooth((51 - abs(y - mid)) / 27)
        adjust += np.float32(taper * (y - mid))

    def control(factor):
        return cv2.remap(head, x, y - adjust * factor, cv2.INTER_LANCZOS4)

    for k, f in [("traced", 0.0), ("allow", 0.10), ("spare", 0.17)]:
        src = control(f)
        save("studyeye" + k, Image.fromarray(src))
        save("studymacro" + k, Image.fromarray(src[292:932, 128:896]))
    brief = (
        "Unretouched, crisp close-up clinical camera photograph of a 22-year-old woman with "
        "alopecia universalis in a blue crew neck shirt. Entirely bare scalp and brow bones. "
        "Open relaxed green eyes with smooth bare eyelid rims, looking directly forward. Fine "
        "faint freckles. Bare ears. Soft closed smile. Even diffuse illumination from all sides."
    )
    for name, key, w, d, wan in [
        ("tracehd", "traced", 1536, 0.13, True),
        ("allowhd", "allow", 1536, 0.14, True),
        ("sparehd", "spare", 1536, 0.16, True),
        ("allowclear", "allow", 1536, 0.14, False),
        ("allownative", "allow", 2048, 0.105, True),
        ("allowdeep", "allow", 2048, 0.195, True),
    ]:
        edit(
            name,
            brief,
            start="studyeye" + key,
            plain=True,
            w=w,
            h=5 * w // 4,
            denoise=d,
            steps=6,
            wan=wan,
        )
    for k in ("traced", "allow", "spare"):
        edit(
            "open" + k,
            "Macro photograph of the naturally open green eyes of an adult woman with total alopecia. "
            "Smooth bare lids, faint eyelid creases, clear bare skin, even diffuse light.",
            start="studymacro" + k,
            plain=True,
            w=1536,
            h=1280,
            denoise=0.18,
            steps=6,
            wan=True,
        )
    old = [
        "inputs/target",
        "inputs/studylevel",
        "labframe",
        "inputs/studybald",
        "pearl",
        "shapeview",
        "flatview",
        "detailfront",
    ]
    rows = study(old + ["inputs/studyeye" + k for k in ["traced", "allow", "spare"]])
    (OUT / "aperture.json").write_bytes(bank.encode(rows))


if __name__ == "__main__":
    plan()
