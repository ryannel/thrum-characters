"""Neutral stance and shaped silhouettes against the selected design. No projected image colour."""

import numpy as np
from PIL import Image, ImageDraw
from studio import font
from target import HOME, read, SUBJECT
from bind import load
import cv2


def outline(mask, width):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width * 2 + 1, width * 2 + 1))
    u = mask.astype("u1")
    return cv2.dilate(u, k) != cv2.erode(u, k)


def compare():
    sets = [load(k) for k in ("pose", "shape")]
    key = ("front", "left", "right45")
    full = Image.new("RGB", (2 * 1540 + 22, 1252), "#f9f8f4")
    text = ImageDraw.Draw(full)
    for i, (fit, x) in enumerate(sets):
        v, j = fit.stance(x).single()
        title = [
            "01    /    Standard rig in pose",
            f"02    /    Proportions fitted to {SUBJECT.stem}",
        ][i]
        a = 1540 * i + 25
        text.text((a + 20, 28), title, font=font(44, True), fill="#243543")
        b = a
        for name, w in zip(key, [608, 330, 537]):
            ob = next(o for o in fit.views if o.name == name)
            hit, _, _ = ob.raster(v, fit.space.faces, x[fit.chunk[name]])
            mask = hit >= 0
            view = np.full((*mask.shape, 3), [235, 236, 231], dtype="u1")
            view[ob.mask] = [244, 158, 66]
            view[mask] = [51, 81, 96]
            view[mask & ob.mask] = [121, 151, 154]
            view[outline(ob.mask, 2)] = [225, 103, 36]
            crop = Image.fromarray(view).crop((341 - w // 2, 0, 341 - w // 2 + w, 1023))
            full.paste(crop, (b, 106))
            b += w + 9
        label = "pose" if i == 0 else "shape"
        scores = read(HOME / "parametric" / (label + ".json"))["metrics"]
        mean = np.mean([v["iou"] for v in scores.values()])
        text.text(
            (a + 17, 1158),
            f"{mean * 100:.1f}% average silhouette overlap",
            font=font(40, True),
            fill="#243543",
        )
        text.text(
            (a + 967, 1163), "Orange traces the target", font=font(36), fill="#ab461b"
        )
    full.save(HOME / "review/outline.png")
    full.thumbnail((1480, 1000), Image.Resampling.LANCZOS)
    full.save(HOME / "review/outline.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    compare()
