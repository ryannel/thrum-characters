"""Find narrow party walls from persistent seams and breaks in window rhythm."""

from bisect import bisect_right
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from . import party


def persistence(plate, image, windows):
    """Reward vertical contrast persisting between storeys, outside the sashes."""
    ppm = plate.ppm
    y1, y2 = [max(0, round((plate.top - z) * ppm)) for z in [13.5, 3.8]]
    lab = cv2.cvtColor(image[y1:y2].astype(np.float32) / 255, cv2.COLOR_BGR2LAB)

    def gradient(metres):
        sigma = metres * ppm
        smooth = gaussian_filter1d(lab, sigma, axis=1)
        return np.linalg.norm(
            np.diff(smooth, axis=1, prepend=lab[:, :1]) * sigma, axis=2
        )

    edge = np.maximum(gradient(0.021), gradient(0.083))
    span = 2 * round(0.022 * ppm) + 1
    edge = cv2.dilate(np.clip((edge - 1.0) / 11.0, 0, 1), np.ones((1, span), np.uint8))
    # A window jamb often resembles an edge for one floor, but rarely for 80% of the wall.
    profile = edge.mean(0) * 0.45 + np.percentile(edge, 20, axis=0) * 0.55
    axis = np.arange(len(profile)) / ppm
    contact = np.zeros_like(axis)
    casing = np.zeros_like(axis)
    gap = np.ones_like(axis)
    for x, z, w, h, confidence in windows:
        if 5.2 <= z <= 15.6 and h > 0.82 and confidence > 0.28:
            dx = abs(axis - x) - w * 0.5
            if confidence > 0.42:
                gap = np.minimum(gap, dx)
            contact += confidence * np.clip(1 - dx / 0.14, 0, 1)
            casing += confidence * np.exp(-np.power(dx / 0.18, 2))
    clearance = 0.64 + 0.36 * np.clip(gap / 0.52, 0, 1)
    return profile * clearance / (1 + contact * 2 + casing * 0.4)


def rhythm(axis, windows):
    """Symmetric agreement of the nearest vertical stacks, with partial coverage."""
    groups = windows[
        (windows[:, 1] > 5.2)
        & (windows[:, 1] < 17)
        & (windows[:, 4] > 0.31)
        & (windows[:, 3] > 0.81)
    ]
    if not len(groups):
        return np.zeros_like(axis)
    result = []
    # The matrix only needs detections within a few metres of each candidate.
    for x in axis:
        rows = groups[abs(groups[:, 0] - x) < 2.7]
        left, right = rows[rows[:, 0] < x], rows[rows[:, 0] > x]
        if min(len(left), len(right)) < 1:
            result.append(0.0)
            continue

        def weight(group):
            return (1 - np.maximum(np.abs(x - group[:, 0]) - 1.5, 0) / 1.2) * group[
                :, 4
            ].clip(0.25, 0.62)

        a, b = weight(left), weight(right)
        dist = (left[:, None, 1:4] - right[None, :, 1:4]) / [0.51, 0.49, 0.72]
        similarity = np.exp(-np.sum(dist**2, axis=2))
        err = 1 - 2 * (a @ similarity @ b) / (a @ a + b @ b + 0.0001)
        result.append(float(np.clip(err, 0, 1)))
    return np.array(result)


def select(peaks, length, minimum=3.4):
    """Choose a consistent sequence, with no supplied lot count or assumed pitch."""
    choices = sorted(
        (p for p in peaks if minimum <= p["x"] <= length - minimum and p["accepted"]),
        key=lambda p: p["x"],
    )
    positions = [p["x"] for p in choices]
    best = [(0.0, [])]
    for i, peak in enumerate(choices):
        before = bisect_right(positions, peak["x"] - minimum + 1e-6, hi=i)
        prev, group = best[before]
        add = (prev + peak["strength"], group + [peak["x"]])
        best.append(max(best[-1], add, key=lambda item: item[0]))
    return [0] + best[-1][1] + [length]


def split(image, plate, windows):
    colour, prior = party.split(image, plate, windows)
    paint, _ = party.breaks(image, plate, windows)
    edge = persistence(plate, image, windows)
    ridges = find_peaks(edge, prominence=0.05, distance=0.65 * plate.ppm)[0]
    known = {round(i["x"] * plate.ppm): i for i in prior if i["x"] in colour}
    indices = sorted(set(ridges.tolist()) | set(known))
    diffs = rhythm(np.array(indices) / plate.ppm, windows)
    peaks = []
    for i, diff in zip(indices, diffs, strict=True):
        x = i / plate.ppm
        # Treat paint as one independent vote. Seams need a rhythm change too.
        stable = i in known and known[i]["delta"] >= 11
        joint = edge[i] >= 0.31 and diff >= 0.47 and paint[i] >= 12
        if not stable and edge[i] < 0.18:
            continue
        weight = min(1.3, paint[i] / 36) + edge[i] * 1.14 + diff * 0.97
        peaks.append(
            dict(
                x=round(x, 3),
                strength=round(float(weight), 3),
                seam=round(float(edge[i]), 3),
                cadence=round(float(diff), 3),
                paint=round(float(paint[i]), 2),
                consensus=bool(stable and joint),
                accepted=bool(stable or joint),
            )
        )
    cuts = select(peaks, plate.span)
    for p in peaks:
        p["selected"] = p["x"] in cuts
    return cuts, peaks
