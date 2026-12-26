"""Krea image-conditioning masks registered to the approved portrait, in camera pixels."""

import cv2
import numpy as np
from PIL import Image
from krea_portrait import INPUT, edit

# Eyelid aperture curves on the registered exposure at (300,550).
# Avoid the specular reflex, sclera and iris. Preserve natural crease spacing.
UPPER = [
    [
        (42, 64),
        (53, 55),
        (68, 47),
        (85, 42),
        (99, 41),
        (114, 43),
        (129, 49),
        (145, 60),
        (152, 64),
    ],
    [
        (278, 65),
        (290, 54),
        (304, 46),
        (319, 41),
        (335, 39),
        (350, 41),
        (366, 47),
        (379, 55),
        (388, 63),
    ],
]
LOWER = [
    [(42, 64), (62, 70), (82, 73), (100, 73), (118, 71), (135, 67), (152, 64)],
    [
        (278, 65),
        (294, 66),
        (311, 70),
        (331, 73),
        (347, 73),
        (363, 71),
        (378, 67),
        (388, 63),
    ],
]
BROWS = [
    [
        (270, 586),
        (277, 537),
        (310, 509),
        (351, 493),
        (393, 502),
        (431, 511),
        (486, 525),
        (486, 571),
        (438, 554),
        (386, 544),
        (348, 544),
        (324, 555),
    ],
    [
        (550, 570),
        (554, 516),
        (591, 509),
        (631, 495),
        (681, 491),
        (719, 515),
        (734, 543),
        (742, 585),
        (707, 551),
        (685, 540),
        (653, 541),
        (599, 553),
    ],
]


def features():
    img = np.array(Image.open(INPUT / "studylevel.png"))
    brow = np.zeros(img.shape[:2], np.uint8)
    lid = np.zeros_like(brow)
    cv2.fillPoly(brow, [np.array(row, np.int32) for row in BROWS], 255)
    brow = cv2.dilate(brow, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 27)))
    for i, (up, lo) in enumerate(zip(UPPER, LOWER)):
        up = np.array(up) + [300, 550]
        lo = np.array(lo) + [300, 550]
        x = np.arange(
            up[0, 0] - (41 if i == 0 else 0), up[-1, 0] + (1 if i == 0 else 37)
        )
        yu = np.interp(x, *up.T)
        yl = np.interp(x, *lo.T)
        outer = (x < up[0, 0]) | (x > up[-1, 0])
        for xx, y, z, outside in zip(x, yu, yl, outer):
            lid[int(y - 29) : int(y) + 1, xx] = 255
            lid[int(z) : int(z + 24), xx] = 255
            if outside:
                lid[int(y - 40) : int(z + 19), xx] = 255
    return img, brow, lid


def prepare():
    im, brow, lid = features()
    mask = np.maximum(brow, lid)
    # A low-frequency prefill discourages diffusion from simply tracing every hair.
    # This is a conditioning image only. Keep the unaltered reference for all scores.
    guide = cv2.inpaint(im, brow, 7, cv2.INPAINT_NS)
    bg = cv2.GaussianBlur(guide, (0, 0), 7)
    a = cv2.GaussianBlur(brow, (0, 0), 4).astype(float) / 255
    guide = guide * (1 - a[:, :, None]) + bg * a[:, :, None]
    for i, (up, lo) in enumerate(zip(UPPER, LOWER)):
        u, lower = np.array(up), np.array(lo)
        left, right = (301, 453) if i == 0 else (578, 725)
        xx = np.arange(left, right)
        x = xx - 300
        t = np.interp(x, *u.T) + 550
        b = np.interp(x, *lower.T) + 550
        offset = -1 if i == 0 else 1
        side = np.clip((x - u[0 if i == 0 else -1, 0]) * offset / 37, 0, 1)
        for sig, coord in [(-1, t), (1, b)]:
            for d in range(41):
                yy = np.int32(np.rint(coord)) + sig * d
                base = cv2.remap(
                    bg,
                    xx.astype("f")[None],
                    (coord + sig * 21).astype("f")[None],
                    cv2.INTER_LINEAR,
                )[0].astype(float)
                v = (d - (26 if sig < 0 else 19)) * 0.08
                alpha = np.clip(1.0 - v + 0.45 * side, 0, 1) * np.clip(
                    1.95 - side * 1.95, 0, 1
                )
                # Retain a fine natural transition on the bare rim.
                depth = (0.065 if sig < 0 else 0.03) * np.exp(-d / 4) * (1 - side)
                col = base * (1.0 - depth[:, None]) + np.array([4, -3, -1])
                guide[yy, xx] = (
                    guide[yy, xx] * (1 - alpha[:, None]) + col * alpha[:, None]
                )

    def save(name, p):
        return Image.fromarray(np.uint8(np.clip(p, 0, 255))).save(
            INPUT / ("study" + name + ".png")
        )

    save("base", guide)
    save("features", mask)
    soft = cv2.GaussianBlur(mask, (0, 0), 4)
    opened = np.asarray(Image.open(INPUT / "studyopen.png"))
    save("free", np.maximum(opened, soft * 0.62))
    save("pin", np.maximum(opened, soft * 0.22))
    save("light", np.maximum(opened, soft * 0.42 + 24))
    for label, margin in [("arc", "free"), ("rim", "pin"), ("tone", "light")]:
        edit("lab" + label, ref="studybase", mask="study" + margin, plain=True)
    edit("labcut", ref="studybase", mask="studypin", boost=1.5)


if __name__ == "__main__":
    prepare()
