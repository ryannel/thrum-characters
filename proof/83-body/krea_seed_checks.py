"""Private head diagnostics on unmodified inputs and Krea photographs.

Masks mark an intensity sample, never a texture, a depth map or proof of
correspondence. Store manual observations before computing predictions.
"""

from zipfile import ZipFile, ZipInfo
import numpy as np
from PIL import Image, ImageDraw
import cv2

from krea_fiducials import LABELS, fit
from krea_landmarks import CHECK, camera
from krea_heads import blocks, possible, OVERRIDE
from krea_headlight import screen, features
from krea_seed_guide import filename
from krea_seed_review import get, rows, gallery
from krea_seed_export import verify_archive
from krea_camera import CAMERAS
from krea_repeat import VIEWS10
from krea_switch import ROOT, FIRST, INPUT
from krea_trial import link
from krea_review import digest, bank

MARKS = {
    "front": [
        [293.5, 486.5],
        [471.5, 486],
        [254, 492],
        [330, 495],
        [432, 495],
        [510, 492],
        [358.5, 596],
        [405, 596],
        [309, 659],
        [458, 660],
    ],
    "quarter": [
        [162, 485],
        [286, 488],
        None,
        [189, 493],
        [259, 496],
        [327, 492],
        None,
        [197, 598],
        None,
        [274, 664],
    ],
    "rightquarter": [
        [479, 486.5],
        [604, 488],
        [442, 492],
        [507, 495],
        [578, 497],
        None,
        [568, 597],
        None,
        [490, 660],
        None,
    ],
    "lowleft": [
        None,
        [291, 276],
        None,
        None,
        [272, 298],
        [326, 270],
        None,
        [206, 346],
        None,
        [277, 385],
    ],
    "lowright": [
        [476, 278],
        None,
        [441, 276],
        [501, 303],
        None,
        None,
        [565, 347],
        None,
        [489, 384],
        None,
    ],
}
# These cover the visible openings of both eyes in the low cameras.
SPECIAL = {
    "lowleft": [
        (287, 277, 63, 38, -28),
        (168, 381, 32, 55, 26),
        (192, 354, 73, 53, 18),
        (218, 420, 118, 50, -31),
    ],
    "lowright": [
        (478, 278, 62, 38, 28),
        (612, 400, 29, 53, -22),
        (575, 357, 72, 54, -18),
        (553, 413, 116, 48, 31),
    ],
}


def guard(v, rgb):
    if rgb.shape != (960, 768, 3) or v not in CAMERAS:
        raise ValueError("Check pose and size")
    if v in SPECIAL:
        terms = [tuple(t * 1280 / 768 for t in s[:4]) + (s[-1],) for s in SPECIAL[v]]
    else:
        terms = features(v, rgb, manual=OVERRIDE.get(v))
    exclusion = screen(rgb.shape[:2], terms).max(0) > 0
    return possible(rgb, dict(protection=exclusion))


def high_frequency(before, after, valid):
    """Local contrast after subtracting a two-pixel blur, in green code values."""
    if (
        before.shape != after.shape
        or valid.shape != before.shape[:2]
        or valid.dtype != np.bool_
        or valid.sum() < 128
    ):
        raise ValueError("Check shared sample")

    def channel(p):
        grey = p[:, :, 1].astype("f")
        return (grey - cv2.GaussianBlur(grey, (0, 0), 2))[valid]

    a, b = channel(before), channel(after)
    va, vb = float(a.std()), float(b.std())
    return dict(
        pixels=int(valid.sum()),
        guide=round(va, 4),
        photo=round(vb, 4),
        ratio=round(vb / va, 4) if va > 1.0e-5 else None,
        correlation=round(float(np.corrcoef(a, b)[0, 1]), 5)
        if min(va, vb) > 1.0e-5
        else None,
    )


def overlay(v, photo, marks, checks):
    im = Image.fromarray(photo)
    pen = ImageDraw.Draw(im)
    if v in checks:
        for pt in checks[v]["points"].values():
            x, y = pt["predicted"]
            pen.line((x, y, *pt["observed"]), fill="white", width=2)
            pen.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#ff7349", outline="#18272d")
    for p in marks[v]:
        if p:
            x, y = p
            pen.ellipse(
                (x - 2.5, y - 2.5, x + 2.5, y + 2.5), fill="#39f8e6", outline="#18272d"
            )
    return im


def check():
    names = ["oneahead" + v for v in CAMERAS]
    r = rows(names)
    checks = fit(MARKS, {v: camera(v, (768, 960)) for v in CHECK})
    selected = {}
    other = {}
    mask_records = {}
    edges = {}
    for v, n in zip(CAMERAS, names):
        source = INPUT / filename(v, True, "fit", "start")
        if digest(source) != r[n]["inputs"][source.name]:
            raise ValueError("Changed source")
        with Image.open(source) as s, Image.open(get(n)) as original:
            prior = np.asarray(s.convert("RGB"))
            rgb = np.asarray(original.convert("RGB"))
        mask = guard(v, rgb)
        layer = "seedguard" + v
        if get(layer).with_suffix(".sent").exists():
            raise ValueError("Unexpected original")
        Image.fromarray(np.uint8(mask) * 255).save(get(layer))
        mask_records[layer] = dict(size=[768, 960], photo=digest(get(layer)))
        # Restrict the comparison to cells away from the border of both.
        shared = mask & guard(v, prior)
        roi = np.zeros_like(shared)
        roi[211:371, 258:494] = True
        data = dict(
            photo=r[n]["photo"],
            pixels=int(mask.sum()),
            selected=blocks(rgb, mask),
            commonPhoto=blocks(rgb, shared),
            commonGuide=blocks(prior, shared),
            contrast=high_frequency(prior, rgb, shared),
        )
        if v in ("front", "quarter", "rightquarter"):
            data["scalp"] = high_frequency(prior, rgb, shared & roi)
        selected[v] = data
        if v in MARKS:
            name = "seedmarks" + v
            if get(name).with_suffix(".sent").exists():
                raise ValueError("Unexpected original")
            overlay(v, rgb, MARKS, checks).save(get(name), compress_level=3)
            other[name] = dict(photo=digest(get(name)), size=[768, 960])
            edges[VIEWS10[CAMERAS.index(v)]] = name
    first = gallery("A head", dict(zip(VIEWS10, names)), r)
    second = gallery("A marks", edges, other)
    third = gallery("A sample", dict(zip(VIEWS10, mask_records)), mask_records)
    result = dict(
        labelOrder=LABELS,
        marks=MARKS,
        views=selected,
        low=checks,
        annotations=other,
        samples=mask_records,
        urls=[link(first, second, "Fit", angle) for angle in ("Low L", "Low R")]
        + [link(first, third)],
    )
    out = bank.encode(result)
    (ROOT / "checks.json").write_bytes(out)
    path = FIRST / "Orla-Krea-seed-checks.zip"
    with ZipFile(path, "w") as z:
        z.writestr(ZipInfo("evidence.json"), out)
        z.writestr(
            ZipInfo("README.txt"),
            b"""Blue-green points are manual readings. Orange points are predictions
from level views using the specified cameras. A white mask only selects skin
for a lighting test. It excludes the eyelids including visible lashes.
Never use these masks as albedo or a signal to bake. The scalp texture,
nostril positions and eyelid margins include invented details. Scalp contrast
increases while pointwise correspondence with the guide is weak.
""",
        )
        for group, folder in (
            (r, "photos"),
            (mask_records, "samples"),
            (other, "traces"),
        ):
            for n, data in group.items():
                if digest(get(n)) != data["photo"]:
                    raise ValueError(n)
                z.writestr(ZipInfo(folder + "/" + n + ".png"), get(n).read_bytes())
    verify_archive(path)
    return result


if __name__ == "__main__":
    check()
