"""Small cast discriminability check. Compare matching angles after eye registration."""

import json
import cv2
import numpy as np
from measure import distance, detect
from texture import sheet, rgb, correlation

DEVELOPMENT = ("orla", "arun", "mara", "ivar", "ren")
ANGLES = ("Front", "L 45", "R 45")


def region(image, face):
    """Fixed central ellipse in pupil coordinates. Suppress colour and broad lighting."""
    y, x = np.mgrid[-88:136, -96:96].astype("f") / 96
    u, v = face["eyes"]
    a, b = face["axis"]
    px = (x * a - y * b) * face["pupil"] + u
    py = (y * a + x * b) * face["pupil"] + v
    mask = ((x / 0.84) ** 2 + ((y - 0.28) / 1.01) ** 2) < 1
    if (
        px[mask].min() < 0
        or py[mask].min() < 0
        or px[mask].max() >= image.shape[1] - 1
        or py[mask].max() >= image.shape[0] - 1
    ):
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    patch = cv2.remap(gray, px, py, interpolation=cv2.INTER_CUBIC).astype("f")
    values = cv2.GaussianBlur(patch, (0, 0), 2) - cv2.GaussianBlur(patch, (0, 0), 19)
    return values[mask]


def face_data(row, angle):
    f = row["frames"][angle]
    im = rgb(f)
    if angle == "Front":
        face = f.get("face")
    elif row["kind"] == "body":
        x, y, w, h = f["box"]
        # The entire top strip allows shifts when one hand is foreshortened.
        face = detect(
            im, [0, max(0, y - round(h * 0.025)), im.shape[1], int(h * 0.225)]
        )
    else:
        face = detect(im)
    if not face:
        return None, None
    return face, region(im, face)


def anchors(names):
    return {
        name: {a: face_data(row, a) for a in ANGLES}
        for name in names
        for row, _ in [sheet(name, "head")]
    }


def contrast(row, bank, angles=ANGLES):
    out = {}
    for angle in angles:
        face, patch = face_data(row, angle)
        response = {}
        for name, reference in bank.items():
            ref, pattern = reference[angle]
            response[name] = dict(
                error=distance(ref, face),
                structure=round(correlation(pattern, patch), 4)
                if pattern is not None and patch is not None
                else None,
            )
        out[angle] = response
    return out


if __name__ == "__main__":
    references = anchors(DEVELOPMENT)
    tests = {n: contrast(sheet(n, "fine")[0], references) for n in DEVELOPMENT}
    for role in [
        "ten",
        "body",
        "guided",
        "subscription",
        "atlas",
        "shaded",
        "shaded-bust",
    ]:
        tests[role] = contrast(sheet("orla", role)[0], references, ["Front"])
    for name in DEVELOPMENT:
        tests[name + "-multi"] = contrast(sheet(name, "multi")[0], references)
    print(json.dumps(tests, indent=2))
