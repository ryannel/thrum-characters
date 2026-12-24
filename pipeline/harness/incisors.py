"""Visible incisor boundaries in a neutral-aligned adult portrait.

Inputs share the native pixel grid of rest. This measures a narrow band
straddling the midline, in image-plane millimetres. It cannot determine
arch depth, occlusion of the molars, or the hidden shape of a tooth.
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from harness.stage import invert, apply


def strip(rgb, warp, origin, pitch, offset=0.0, step=0.1):
    if (
        pitch <= 0
        or not np.isfinite(pitch)
        or step <= 0
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or np.shape(warp) != (2, 3)
        or np.shape(origin) != (2,)
    ):
        raise ValueError("Check image registration")
    y = np.arange(-15.0, 40.0, step)
    x = np.arange(1.0, 5.0, step)
    x = np.r_[-x[::-1], x] + offset
    grid = np.stack(np.meshgrid(x, y), axis=2) / pitch + origin
    samples = apply(invert(warp), grid.reshape(-1, 2)).reshape(grid.shape)
    if np.any((samples < 0) | (samples > np.array(rgb.shape[1::-1]) - 1)):
        raise ValueError("Lips outside the image")
    colour = cv2.remap(rgb, samples.astype("f"), None, cv2.INTER_CUBIC)
    return y, colour


def observe(rgb, warp, marks, delta, pitch):
    origin = marks[[13, 14]].mean(0)
    lip = (marks[[13, 14]] - origin) * pitch + delta[[13, 14]]
    a, b = lip[:, 1]
    result = {"aperture": float(b - a)}
    if b - a < 3.0:
        return result
    y, c = strip(rgb, warp, origin, pitch, lip[:, 0].mean())
    # Detect a strong negative green-channel edge on both incisors. At
    # either side dark red mucosa can have similar luma but lower G/R.
    green = gaussian_filter1d(c[:, :, 1].astype(float), 1.2, axis=0)
    red = gaussian_filter1d(c[:, :, 0].astype(float), 1.2, axis=0)

    def edge(start, stop, sign):
        ix = np.flatnonzero((y > start) & (y < stop) & (y > y[3]) & (y < y[-4]))
        if not len(ix):
            return None
        before = green[ix - sign * 3]
        after = green[ix + sign * 3]
        quality = before - after
        best = np.argmax(quality, axis=0)
        cols = np.arange(len(best))
        u = ix[best]
        bright = before[best, cols]
        good = (
            (quality[best, cols] > 29.0)
            & (bright > 73.0)
            & (bright > red[u - sign * 3, cols] * 0.68)
        )
        if min(np.mean(s) for s in np.split(good, 2)) < 0.32:
            return None
        v = y[u[good]]
        med = float(np.median(v))
        err = float(np.median(abs(v - med)))
        if err > 0.84:
            return None
        return dict(
            mm=med,
            mad=err,
            support=float(good.mean()),
            brightness=float(np.median(bright[good])),
        )

    upper = edge(a + 0.55, min(a + 13, b - 0.45), 1)
    if upper is None:
        return result
    result.update(upper=upper)
    low = edge(max(upper["mm"] + 1.5, b - 11.0), b - 0.4, -1)
    if low:
        result.update(lower=low)
    elif b - upper["mm"] < 4.2:
        # The lower edge is occluded. Do not treat this as a second
        # measurement. It only supplies a nearly closed bite prior.
        result.update(close=True)
    return result
