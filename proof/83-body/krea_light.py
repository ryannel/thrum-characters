"""Colour and mask conditions for a single Krea portrait exposure."""

import numpy as np
from PIL import Image
import cv2
from krea_margins import features, UPPER, LOWER
from krea_portrait import INPUT, edit


def read(name):
    return np.array(Image.open(INPUT / ("study" + name + ".png")), dtype="f")


def send(name, src):
    Image.fromarray(np.uint8(np.clip(src + 0.5, 0, 255))).save(
        INPUT / ("study" + name + ".png")
    )


def blur(im, r):
    return cv2.GaussianBlur(im, (0, 0), r)


def face():
    im, brow, lid = features()
    base = read("base")
    y, x = np.indices(lid.shape, dtype="f")
    # Reduce the portrait's strong light falloff using the colour difference of
    # matching cheek areas. Preserve the local nose, eyes and lips for shape.
    shade = blur(base, 23)
    left = np.median(shade[652:735, 330:435], axis=(0, 1))
    right = np.median(shade[652:735, 590:695], axis=(0, 1))
    gap = np.clip((520 - x) / 293, -0.56, 0.68)
    lift = (right - left)[None, None, :] * (gap[:, :, None] + 0.17)
    lift += np.exp(-(((x - 469) / 100) ** 2 + ((y - 661) / 143) ** 2))[:, :, None] * [
        18,
        16,
        15,
    ]
    # Use the real aperture boundaries as narrow mask edges.
    eye = np.zeros_like(lid)
    both = np.zeros_like(lid)
    for i, (up, lo) in enumerate(zip(UPPER, LOWER)):
        outline = np.array(up + lo[::-1], np.int32) + [300, 550]
        cv2.fillPoly(eye, [outline.astype("int32")], 255)
        cv2.ellipse(both, (390 + i * 243, 603), (100, 63), 0, 0, 360, 255, -1)
    lift *= 1 - 0.54 * blur(eye.astype("f") / 255, 6)[:, :, None]
    # Protect the real aperture and iris, expose lids and brow skin to Krea.
    mask = np.maximum(read("open"), blur(np.maximum(brow, both).astype("f"), 7))
    mask *= 1 - blur(eye.astype("f") / 255, 2)
    send("around", mask)
    send("aroundsoft", np.maximum(read("open"), mask * 0.83))
    src = base + lift
    # A rough colour block outside the protected surface supplies scale and
    # framing for the generative fill. No part of it is a depth observation.
    dome = ((x - 499) / 271) ** 2 + ((y - 580) / 431) ** 2
    coat = np.full_like(base, 211)
    coat[y > 1125] = [38, 88, 142]
    coat[((x - 512) / 165) ** 2 + ((y - 985) / 202) ** 2 < 1] = [202, 157, 138]
    head = (dome < 1) | (
        (((x - 499) / 316) ** 2 + ((y - 696) / 97) ** 2 < 1) & (abs(x - 499) > 220)
    )
    coat[head] = [212, 166, 146]
    coat[head] -= (14 * dome[head])[:, None]
    coat = blur(coat, 5)
    alpha = read("open")[:, :, None] / 255
    marked = coat * alpha + src * (1 - alpha)
    send("marked", marked)
    send("even", src)
    return left, right


A = "A front-facing passport photograph of a completely bald 22-year-old woman with total alopecia. She has a smooth bald head with a continuous dome of pale freckled skin, both ears fully exposed and bare. Eyebrows and eyelashes entirely absent. She wears a blue crew neck shirt. Her eyes are green. Straight-on direct frontal soft flash, evenly exposed across her whole face and neck, plain light grey studio background. Extremely fine irregular freckles across cheeks and nose, subtler on forehead and scalp. Sharp unretouched photograph."
B = "Medical archive, adult female patient with alopecia universalis, close photograph of her entirely bald head and neck from the front. Her eyelids and brow bone are bare skin, green eyes. Small round freckles scattered sparsely all over her fair scalp and face. Plain grey backdrop and blue crew neck shirt. Even flat diffuse frontal lighting, natural photographic texture."


def plan():
    print(face())
    for name, prompt, seed, w in [
        ("alfa", A, 707, 1024),
        ("bravo", B, 88, 1024),
        ("charlie", B, 707, 1280),
        ("delta", A, 42, 1280),
    ]:
        edit(
            name,
            prompt,
            ref="studymarked",
            mask="studyaround",
            plain=True,
            w=w,
            h=w * 5 // 4,
            seed=seed,
        )


if __name__ == "__main__":
    plan()
