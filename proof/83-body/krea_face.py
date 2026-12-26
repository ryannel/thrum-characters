"""Krea conditions for cleaned face detail on the registered photographic front."""

from krea_light import blur, send, UPPER, LOWER, features
from krea_portrait import HOME, digest, edit
from scipy.interpolate import PchipInterpolator
import numpy as np
from PIL import Image
import cv2


def smooth(a):
    t = np.clip(a, 0, 1)
    return t * t * (3 - 2 * t)


def gauss(x, c, r):
    return np.exp(-0.5 * ((x - c) / r) ** 2)


def ellipse(x, y, c, d, r, s):
    return gauss(x, c, r) * gauss(y, d, s)


def maskimg(r):
    return np.array(Image.open(HOME / (r + ".png")).convert("RGB"), np.float32)


def face_input(*, lid_curve=None):
    if digest(HOME / "labframe.png") != (HOME / "labframe.sha").read_text():
        raise ValueError("Check Krea input")
    im = maskimg("labframe")
    y, x = np.indices(im.shape[:2], dtype="f")
    _, brow, _ = features()
    cv2.ellipse(brow, (722, 535), (24, 38), -30, 0, 360, 255, -1)
    cv2.ellipse(brow, (303, 556), (26, 36), 30, 0, 360, 255, -1)
    earring = (x - 773) ** 2 + (y - 673) ** 2 < 14**2
    src = im.copy()
    src[earring] = cv2.inpaint(
        np.uint8(im), np.uint8(earring * 255), 5, cv2.INPAINT_NS
    )[earring]
    # Fit broad spatial exposure from clean forehead and cheek patches only.
    fall = smooth((y - 224) / 310) * smooth((1065 - y) / 117)
    rel = (
        smooth((src[:, :, 0] - src[:, :, 2] - 8) / 40)
        * fall
        * smooth((x - 210) / 105)
        * smooth((814 - x) / 92)
    )
    gain = (0.23 + 1.01 * np.tanh((523 - x) / 89)) * rel
    balanced = src + gain[:, :, None] * [23.0, 30.0, 34.0]
    balanced += ellipse(x, y, 487, 711, 55, 123)[:, :, None] * [12, 14, 14]
    balanced += ellipse(x, y, 430, 909, 74, 63)[:, :, None] * [6, 6, 3]
    balanced += ellipse(x, y, 338, 515, 57, 79)[:, :, None] * [6, 9, 10]
    # Keep low light at the pupil, nostril and mouth instead of lifting black.
    fade = smooth((src[:, :, 0] - 42) / 81)
    balanced = src + (balanced - src) * fade[:, :, None]
    # Use fine-scale residuals from adjacent bare skin at the same scale as
    # a guide to diffusion. No painted eyebrow or iris, and no borrowed identity.
    balanced += ellipse(x, y, 478, 644, 24, 51)[:, :, None] * [18, 12, 10]
    balanced -= ellipse(x, y, 407, 765, 52, 66)[:, :, None] * [11, 7, 5]
    pref = balanced.copy()
    tissue = balanced - blur(balanced.astype("f"), 2.1)
    brow = cv2.dilate(brow, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 15)))
    region = brow > 0
    base = cv2.inpaint(np.uint8(np.clip(balanced, 0, 255)), brow, 5, cv2.INPAINT_NS)
    base = blur(base.astype("f"), 10)
    take = blur(region.astype("f"), 8)[:, :, None]
    mass = blur((~region).astype("f"), 34)
    estimated = blur((balanced * (~region)[:, :, None]).astype("f"), 34) / np.maximum(
        0.03, mass[:, :, None]
    )
    fill = (
        0.28 * estimated
        + 0.08 * base
        + 0.64 * np.array([207, 169, 149])
        - np.maximum(0, (np.abs(x - 512) - 120) * 0.17)[:, :, None]
        + np.roll(tissue, 167, axis=0) * 0.92
    )
    pref = pref * (1 - take) + fill * take
    # Locate the eyelid crease on the reference. The skin between the fold
    # and the opening needs a separate fill from the skin below the eye.
    for i, (up, lo) in enumerate(zip(UPPER, LOWER)):
        u, b = np.array(up).astype(float), np.array(lo).astype(float)
        u[:, 1] += 0.8
        b[:, 1] -= 0.4
        if not i:
            u[:, 1] += [-2, 0, 0, 0, 0, 0, 0, 0, 0]
            b[:, 1] += [-2, -1, -1, 0, 0, 0, 0]
        else:
            u[:, 1] += [0, 0, 1, 1, 1, 1, 1, 1, 0]
            b[:, 1] += [0, 0, 0, -1, -1, 0, 0, 0]
        if lid_curve is not None:
            u, b = lid_curve(i)
        xx = x - 300
        t = np.clip((xx - u[0, 0]) / (u[-1, 0] - u[0, 0]), 0, 1)
        extent = np.maximum(0, np.sin(np.pi * t)) ** 0.7
        uval = PchipInterpolator(*u.T)(np.clip(xx, u[0, 0], u[-1, 0])) + 550
        bval = PchipInterpolator(*b.T)(np.clip(xx, b[0, 0], b[-1, 0])) + 550
        distance = np.maximum(uval - y, y - bval)
        axis = (xx - u[0 if i == 0 else -1, 0]) * (-1 if i == 0 else 1)
        outer = smooth((axis + 2) / 12)
        inner = smooth((axis + 111) / 16)
        ramp = (
            smooth((distance + 1.7) / 2.1)
            * smooth((60 - distance) / 24)
            * inner
            * smooth((57 - axis) / 31)
        )
        center = 390 + i * 243
        # A soft colour continuation with a retained supratarsal fold.
        field = blur(pref.astype("f"), 23)
        sample = field[664, np.clip(x.astype(int), center - 80, center + 80)]
        colour = sample * 0.44 + np.array([204, 158, 138]) * 0.56
        crease = uval - 16 * extent - 3
        relieffactor = (
            gauss(y, crease, 1.25) * extent * 0.17
            + gauss(y, crease, 7) * extent * 0.054
        )
        relieffactor += (
            gauss(y, uval - 1.6, 1.6) * extent * 0.22
            + gauss(y, bval + 1.2, 1.4) * extent * 0.16
        )
        relieffactor += gauss(y, bval + 12, 1.4) * extent * 0.052
        relieffactor -= gauss(y, uval - 9, 4) * extent * 0.053
        profile = colour * (1 - relieffactor[:, :, None])
        profile += (gauss(distance, 1.5, 2.1) * (1 - outer))[:, :, None] * [9, -6, -4]
        profile += np.roll(tissue, -97, axis=0) * 0.75
        # The inferred edge fades smoothly into the observed cheek and temple.
        alpha = smooth((distance - 12) / 32) * 0.85
        skin = blur(pref.astype("f"), 13) + np.roll(tissue, -97, axis=0) * 0.8
        profile = profile * (1 - alpha[:, :, None]) + skin * alpha[:, :, None]
        pref = pref * (1 - ramp[:, :, None]) + profile * ramp[:, :, None]
    if lid_curve is not None:
        return pref
    send("bald", pref)
    send("baldlight", balanced)
    send(
        "inspect",
        np.maximum(blur(brow.astype("f"), 7), blur(earring.astype("f") * 255, 3)),
    )
    return pref


def plan():
    face_input()
    command = "Remove her eyebrows, all upper and lower eyelashes and both earrings, leaving smooth bare skin with natural fine pores. Preserve exactly the same bald woman, green irises, eyelid folds, fine scattered freckles and closed-mouth smile. Soft, completely even front lighting against a plain grey background."
    text = "Front photograph of an adult woman with total alopecia universalis, entirely bald, smooth bare forehead, completely bare brow bones and eyelid margins. Green eyes. Gentle smile. Natural light freckles over very fair Irish skin. Blue crew neck shirt, grey studio backdrop. Even frontal diffuse light, natural colour, unretouched high resolution full frame digital camera photograph."
    edit("bareedit", command, ref="studybald", boost=2)
    edit("barein", command, ref="studybald", boost=1.5, mask="studyinspect")
    edit("barefine", text, plain=True, start="studybald", w=1280, h=1600, denoise=0.18)
    edit("barehd", text, plain=True, start="studybald", w=1536, h=1920, denoise=0.27)


if __name__ == "__main__":
    plan()


def delicate():
    # Test whether omitting texture tokens avoids Turbo's added age and spots.
    short = "Clean colour studio photo of a 22-year-old woman with alopecia universalis, entirely bald, clear youthful porcelain skin, bare eyelids, green eyes. Smooth skin. Gentle closed smile. Blue crew neck shirt. Soft flat diffuse illumination."
    for name, d, wan, prompt in [
        ("pearl", 0.1, True, short),
        ("linen", 0.14, False, short),
        ("quiet", 0.085, False, ""),
        ("ivory", 0.18, True, short),
    ]:
        edit(
            name,
            prompt,
            start="studybald",
            plain=True,
            w=1280,
            h=1600,
            denoise=d,
            steps=6,
            wan=wan,
        )


def detail_eyes():
    from krea_portrait import INPUT
    from krea_light import send

    src = np.array(Image.open(INPUT / "studybald.png"))
    send("gaze", src[292:932, 128:896])
    r = "Extreme close-up studio photograph of the green eyes and cheeks of a twenty-two year old Irish woman with alopecia universalis. Soft folded eyelids with smooth bare rims, entirely bare eyebrows. Delicate youthful skin, luminous even cross-polarized lighting. 100mm macro lens."
    for name, d, prompt in [
        ("glance", 0.19, r),
        ("gaze", 0.27, r),
        (
            "clear",
            0.14,
            "Macro photograph of a young adult with naturally bare smooth skin, in perfectly even illumination.",
        ),
        ("detail", 0.09, ""),
    ]:
        edit(
            "eye" + name,
            prompt,
            start="studygaze",
            plain=True,
            w=1536,
            h=1280,
            denoise=d,
            steps=6,
        )
