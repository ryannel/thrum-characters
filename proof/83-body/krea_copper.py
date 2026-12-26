"""Camera guide using one freshly generated 707 as the only appearance source.

All measurements here belong to focusoriginal707s1. A supplied photograph is
never loaded. These arrays are conditioning only. Never count them as output.
"""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

from krea_cast_review import level
from krea_seed_guide import BASE, smooth
from krea_latent_run import ROOT, check
from krea_seed_review import reception

N = "focusoriginal707s1"
PIN = "ce334add2018a9f329ef3655bc58ec52817f4fb0d26a4e55b2ad12e02e8e8746"
FACE = dict(eyes=[399.78, 378.5], axis=[0.984146, 0.177358], pupil=149.23)
# Visible interior of each opening in the level 240px pupil grid. Exclude
# eyelashes, lid pigment and the far corners where an edge cannot be traced.
RIMS = (
    (
        [123, 132, 147, 161, 178, 190, 204, 217, 228, 237],
        [304, 301, 294, 288, 284, 285, 287, 294, 303, 310],
        [304, 308, 312, 315, 317, 317, 315, 313, 312, 310],
    ),
    (
        [368, 378, 392, 405, 417, 431, 441, 453, 464, 471],
        [312, 305, 295, 289, 285, 284, 285, 290, 297, 303],
        [312, 312, 313, 316, 317, 316, 314, 311, 308, 303],
    ),
)


@lru_cache(maxsize=1)
def registered():
    row = check()[N]
    if row["inputs"] or reception(N, row, directory=ROOT)["photo"] != PIN:
        raise ValueError("Restore the exact text-only 707")
    with Image.open(ROOT / (N + ".png")) as photo:
        frame = level(photo.convert("RGB"), FACE, ipd=240).astype("f")
    if frame.shape != (750, 600, 3):
        raise ValueError("Check registration")
    y, x = np.indices(frame.shape[:2], dtype="f")

    def oval(cx, cy, w, h, feather=0.52):
        return smooth((1 - ((x - cx) / w) ** 2 - ((y - cy) / h) ** 2) / feather)

    # Estimate the horizontal lighting component from the low-pass difference
    # between corresponding sides. Preserve asymmetry at shorter scales.
    smooth_field = cv2.GaussianBlur(frame, (0, 0), 27)
    leveled = frame + 0.49 * (smooth_field[:, ::-1] - smooth_field)
    broad = cv2.GaussianBlur(leveled, (0, 0), 24)
    mid = cv2.GaussianBlur(leveled, (0, 0), 5)
    mouth = oval(306, 540, 132, 62)
    tip = oval(306, 453, 81, 48)
    cheeks = oval(179, 441, 95, 115) + oval(429, 436, 93, 119)
    gain = 0.21 + 0.41 * mouth + 0.21 * tip + 0.10 * cheeks
    core = (
        BASE
        + gain[:, :, None] * (broad - BASE)
        + 0.75 * (mid - broad)
        + (leveled - mid)
    )
    flush = smooth((leveled[:, :, 0] - leveled[:, :, 1] - 43) / 25) * mouth
    core += np.float32([5.0, -6.0, -2.0]) * flush[:, :, None]
    sensor = oval(299, 386, 244, 321) * smooth((231 - np.abs(x - 300)) / 42)
    sensor *= smooth((y - 77) / 71) * smooth((691 - y) / 52)
    # Keep brow and lash pigment out of the conditioning signal.
    arc = (
        smooth((174 - abs(y - 227)) / 44)
        * smooth((y - 103) / 63)
        * smooth((386 - y) / 40)
    )
    zone = arc * smooth((119 - abs(abs(x - 300) - 121)) / 29)
    sensor *= 1 - zone
    source = sensor.copy()
    rims = np.zeros_like(sensor)
    for i, (xs, ys, bs) in enumerate(RIMS):
        t = np.clip(x, xs[0], xs[-1])
        hi = PchipInterpolator(xs, ys)(t).astype("f")
        lo = PchipInterpolator(xs, bs)(t).astype("f")
        span = (t - xs[0]) / (xs[-1] - xs[0])
        rise = np.sqrt(np.clip(np.sin(np.pi * span), 0, 1))
        side = np.maximum(xs[0] - x, x - xs[-1])
        edge = np.maximum(hi - y, y - lo)
        inside = smooth((0.5 - edge) / 1.9) * smooth((1.0 - side) / 3)
        lower = np.exp(-0.5 * ((lo + 1.6 - y) / 1.9) ** 2)
        upper = np.exp(-0.5 * ((hi - 2 - y) / 2.3) ** 2)
        fold = np.exp(-0.5 * ((hi - 12 * rise - 3 - y) / 2.2) ** 2)
        tint = np.exp(-0.5 * ((hi - 6 - y) / 24) ** 2)
        rim = BASE - np.float32([14.0, 18.0, 18.0]) * tint[:, :, None]
        rim -= (
            np.float32([23.0, 29.0, 26.0])
            * ((0.58 * lower + 0.75 * upper + fold) * rise)[:, :, None]
        )
        # Smooth flesh around the aperture is invented. Keep green irises.
        gain = smooth((29 - side) / 24) * smooth((48 - edge) / 19)
        core += (rim - core) * gain[:, :, None]
        eye = frame * (1.37 if i == 0 else 1.03) + np.float32([5.0, 7.0, 6.0])
        core += (eye - core) * inside[:, :, None]
        sensor = np.maximum(sensor, gain)
        source = source * (1 - gain) + inside * gain
        rims = np.maximum(rims, inside)
    return np.float32(core.clip(0, 255)), source, rims, sensor


def coordinates(x, y):
    # Register to the guide's pupil centres and the base of its nose.
    k = (7.284 - y) * 240 / 0.615
    v = 300 + np.interp(k, [-300, 0, 151, 248, 430], [-300, 0, 157, 240, 422])
    u = 300 + x * 240 / 0.615 + np.interp(k, [-50, 0, 150, 240, 400], [0, 0, 11, 6, 6])
    return u, v
