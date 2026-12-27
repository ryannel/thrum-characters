"""Find changes of wall colour while ignoring glass, street clutter and the sky."""

import cv2
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d


def samples(image, plate, windows, level=(4.0, 8.0)):
    y = round((plate.top - level[1]) * plate.ppm)
    area = image[y : round((plate.top - level[0]) * plate.ppm)]
    lab = cv2.cvtColor(area.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    mask = np.ones(area.shape[:2], dtype=np.float32)
    for x, z, w, h, p in windows:
        if p < 0.18:
            continue
        u = round(x * plate.ppm)
        v = round((plate.top - z) * plate.ppm) - y
        a, b = round(w * plate.ppm * 0.56), round(h * plate.ppm * 0.55)
        cv2.rectangle(mask, (u - a, v - b), (u + a, v + b), 0, -1)
    return area, lab, mask


def breaks(image, plate, windows):
    area, lab, mask = samples(image, plate, windows)
    ppm = plate.ppm
    mask = (mask * 0.84 + 0.16) * (lab[:, :, 0] > 6)
    cols = np.column_stack(((lab * mask[:, :, None]).sum(0), mask.sum(0)))
    c = np.vstack([np.zeros((1, 4)), np.cumsum(cols, axis=0, dtype=np.float64)])
    x = np.arange(len(cols))

    def mean(pos):
        measure = c[(x + pos).clip(0, len(cols))] - c[x]
        return measure[:, :3] / np.where(abs(measure[:, 3:]) < 1, 1, measure[:, 3:])

    def distance(length):
        n = round(length * ppm)
        diff = (mean(-n) - mean(n)) * [0.75, 1, 1]
        return np.linalg.norm(diff, axis=1)

    grad = np.abs(cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3)).sum(2) * 0.25
    edge = np.clip(grad / 15, 0.0, 1).mean(0)
    edge = gaussian_filter1d(edge, 0.026 * ppm)
    coarse = gaussian_filter1d(distance(1.7), 0.12 * ppm)
    medium = gaussian_filter1d(distance(0.8), 0.07 * ppm)
    score = 0.57 * coarse + 0.43 * medium
    score = score + 20 * edge
    for px, z, w, h, p in windows:
        if not (4 <= z < 10 and p >= 0.36):
            continue
        score[np.abs(x / ppm - px) < w * 0.5 + 0.09] *= 0.14
    score[: round(2 * ppm)] = score[-round(2 * ppm) :] = 0
    sharp = find_peaks(score, distance=round(ppm * 3.4), prominence=6, height=11)[0]
    return score, sharp


def split(image, plate, windows):
    score, sharp = breaks(image, plate, windows)
    peaks = [
        dict(x=round(float(i) / plate.ppm, 3), strength=round(float(score[i]), 2))
        for i in sharp
    ]
    cuts = (
        [0]
        + [
            k["x"]
            for k in peaks
            if k["strength"] >= 21.0 and 3.4 <= k["x"] <= plate.span - 3.4
        ]
        + [plate.span]
    )
    # Local clutter can make a strong edge on one wall. Merge candidates whose
    # dominant paint on both sides agrees over the width of the whole panel.
    if len(cuts) > 2:
        colours = paint(image, plate, windows, cuts)
        tones = cv2.cvtColor(
            (colours.astype(np.float32) / 255)[None], cv2.COLOR_BGR2LAB
        )[0]
        distances = np.linalg.norm(np.diff(tones, axis=0), axis=1)
        for peak in peaks:
            if peak["x"] in cuts:
                peak["delta"] = round(float(distances[cuts.index(peak["x"]) - 1]), 2)
        cuts = (
            [0]
            + [x for x, v in zip(cuts[1:-1], distances, strict=True) if v >= 11]
            + [plate.span]
        )
    return cuts, peaks


def paint(image, plate, windows, cuts):
    area, lab, mask = samples(image, plate, windows)
    result = []
    for a, b in zip(cuts, cuts[1:]):
        sub = slice(round((a + 0.18) * plate.ppm), round((b - 0.18) * plate.ppm))
        valid = mask[:, sub].astype(bool)
        color = lab[:, sub][valid]
        pix = area[:, sub][valid]
        if len(pix) < 30:
            raise ValueError("No visible wall paint")
        median = np.median(color, axis=0)
        err = np.linalg.norm(color - median, axis=1)
        matched = pix[err <= np.percentile(err, 46)]
        result.append(np.median(matched, axis=0).astype(np.uint8))
    return np.array(result)
