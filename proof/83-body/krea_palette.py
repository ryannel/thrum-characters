"""Separate camera shading, pigment guidance and unobserved areas, per view.

Colour previews may include a synthetic frequency layer. The sample masks
exclude the whole head window on the oblique views and the viewing border.
"""

import cv2
import numpy as np
from PIL import Image
from krea_pigment import clean, EYES, grid
from krea_camera import HOME, CAMERAS
from krea_series import (
    export,
    replace,
    native,
    digest,
    bank,
    OUT,
    DIM,
    pixels,
    smooth,
)
from krea_material import outline, process

# Local soft shields in native portrait coordinates for review only. The
# central apertures stay dark so that visible creases remain legible.
FEATURES = {
    "quarter": [(295, 1020, 93, 44, 0, 0.60), (383, 1141, 138, 63, 0, 0.86)],
    "rightquarter": [(980, 1002, 84, 38, 0, 0.60), (904, 1135, 124, 62, 0, 0.86)],
    "profile": [(161, 988, 51, 27, 0, 0.56), (197, 1125, 66, 74, 0, 0.85)],
    "right": [(1145, 994, 59, 31, 0, 0.61), (1072, 1138, 82, 84, 0, 0.85)],
    "lowleft": [(278, 659, 91, 67, 23, 0.71), (376, 759, 136, 68, -23, 0.91)],
    "lowright": [(969, 661, 91, 58, -20, 0.71), (933, 750, 142, 63, 22, 0.89)],
    "front": [(644, 1003, 107, 52, 0, 0.6), (647, 1140, 155, 67, 0, 0.90)],
}


def features(view):
    y, x = grid()
    mask = np.zeros(x.shape, "f")
    terms = list(FEATURES.get(view, []))
    for ox, oy, w, h in EYES.get(view, []):
        angle = -26 if view == "lowleft" else 24 if view == "lowright" else 0
        terms.append((ox, oy, w * 1.1, h * 1.15, angle, 1.0))
    for ox, oy, w, h, angle, amt in terms:
        a = np.float32(np.deg2rad(angle))
        rx, ry = x - ox, y - oy
        u, v = (
            (rx * np.cos(a) + ry * np.sin(a)) / w,
            (ry * np.cos(a) - rx * np.sin(a)) / h,
        )
        mask = np.maximum(mask, amt * smooth((1.0 - u * u - v * v) / 0.71))
    return np.uint8(mask * 255 + 0.5)


def resize(pic, w, h):
    return np.array(Image.fromarray(pic).resize((w, h), Image.Resampling.LANCZOS))


def headwindow(view):
    x, y, a, b = native(view)
    head, projected, local, repair = clean(view)
    w, h = a - x, b - y
    protection = np.zeros((b, DIM[0]), np.uint8)
    protection[y:b, x:a] = resize(features(view), w, h)
    photos = {}
    for key, u in [
        ("revised", head),
        ("projected", projected),
        ("borrowed", local),
        ("repair", repair),
    ]:
        photos[key] = export(key + view, u)
    return resize(head, w, h), protection, photos


def sample_mask(valid, view):
    # Under constraint this is a conservative body-only input. Entire
    # oblique portrait and overlap, range limit and glancing edges withheld.
    x, y, a, b = native(view)
    valid[: b + 192, max(0, x - 192) : a + 192] = 0
    valid[-364:] = 0
    valid[:, :160] = 0
    valid[:, -160:] = 0
    if view.startswith("top"):
        from krea_regions import limbs

        # End-on fingers overlap the wrist here. Do not infer a hand from
        # the visible silhouette, even when colour and angle tests pass.
        left, top, right, bottom = limbs(view)["hand1"]
        valid[top * 4 : bottom * 4, left * 4 : right * 4] = 0
    valid = cv2.erode(valid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    _, lab, stats, _ = cv2.connectedComponentsWithStats(valid)
    valid[stats[lab, 4] < 3400] = 0
    return valid


def observed(view, preview=False):
    if view not in CAMERAS[1:]:
        raise ValueError("Use the registered front")
    x, y, a, b = native(view)
    if preview:
        base = resize(pixels("cycle" + view), *DIM)
    else:
        source = HOME / ("shape" + view + ".png")
        record = bank.read(OUT / ("shape" + view + ".json"))
        if digest(source) != record["shape"]:
            raise ValueError("Wrong camera image")
        base = np.asarray(Image.open(source).convert("RGB")).copy()
    # Only use the prepared head inside the projection window. Keep
    # the samplings used for geometry in a separate, unchanged file.
    window, protected, photos = headwindow(view)
    replace(base, view, window, (x, y, a, b))
    mask = outline(base)
    window_end = b if preview else None
    review, mat, ok = process(base, mask, top=window_end, protected=protected)
    if preview:
        for name, layer in [
            ("phototest", base),
            ("viewtest", review),
            ("colourtest", mat),
        ]:
            export(name + view, layer[y:b, x:a])
        print(view, flush=True)
        return
    keep = sample_mask(ok, view)
    photos.update(
        flat=export("flat" + view, review),
        colour=export("colour" + view, mat),
        mask=export("eligible" + view, keep),
    )
    if np.any(keep[y:b, x:a]):
        raise ValueError("Projected pigment in samples")
    note = dict(source=record["shape"], photos=photos, pixels=int((keep > 0).sum()))
    (OUT / ("colour" + view + ".json")).write_bytes(bank.encode(note))
    print(view, note["pixels"], flush=True)
    return note


if __name__ == "__main__":
    for key in CAMERAS[1:]:
        observed(key)
