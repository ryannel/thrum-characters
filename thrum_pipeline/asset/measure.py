"""Read construction dimensions from the dominant rectified plane of a shop elevation."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..buildings.city.frames import candidates


def bounds(image):
    """Party walls occupy most scan lines. Ignore isolated pots and projections."""
    ink = np.mean(image, axis=2) < 230
    h, w = ink.shape
    cols = np.flatnonzero(ink.mean(0) > 0.38)
    if len(cols) < 0.32 * w or cols[0] < w * 0.003 or cols[-1] > w * 0.997:
        raise ValueError(
            "Need a rectified building on white. Supply a left, right and grade calibration for a tight crop."
        )
    a, b = int(cols[0]), int(cols[-1] + 1)
    rows = np.flatnonzero(ink[:, a:b].mean(1) > 0.55)
    if len(rows) < h * 0.44:
        raise ValueError("Building fills too little of the frame")
    return [a, b, int(rows[-1] + 1)]


def bright_frames(img, ppm, grade):
    # A shop house might have only a handful of long box outlines among thousands of panes.
    chans = img.astype(np.int16)
    grey = chans.mean(2)
    spread = np.ptp(chans, axis=2)
    n = 2 * round(0.021 * ppm) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (n, n))
    for cutoff in (158, 170, 180, 190, 200, 210, 220, 230):
        binary = ((grey > cutoff) & (spread < 56)).astype(np.uint8)
        m = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        stats = cv2.connectedComponentsWithStats(m, 8)[2]
        for x, y, w, h, area in stats[1:].tolist():
            if not (
                0.62 * ppm < w < 1.78 * ppm
                and 1.0 * ppm < h < 2.39 * ppm
                and 1.08 < h / w < 2.75
                and 0.085 < area / (w * h) < 0.72
                and (grade - y - h) > 3.15 * ppm
            ):
                continue
            yield [x, y, w, h], "joinery"


def frame_score(lum, box):
    x, y, w, h = box
    if y <= 0 or x <= 0:
        return 0
    a = cv2.resize(
        lum[y : y + h, x : x + w], (64, 96), interpolation=cv2.INTER_AREA
    ).astype(float)
    cols = np.mean(a[8:-6], axis=0)
    rows = np.mean(a[:, 7:-7], axis=1)
    field = float(np.median(a[9:-8, 8:-8]))
    light = (max(cols[:9].max(), field) + max(cols[-9:].max(), field)) / 2
    runner = rows[36:60].max()
    # Strong vertical borders and the horizontal meeting rail are diagnostic.
    left = cols[:9].max() - field
    right = cols[-9:].max() - field
    contrast = np.clip((light - field) / 96, 0, 1.3)
    symmetry = np.clip(min(left, right) / 90, 0, 1.2)
    rail = np.clip((runner - field) / 64, 0, 1.2)
    return float(contrast * 0.4 + symmetry * 0.37 + rail * 0.23)


def detect(img, b, cal):
    a, e, grade = cal
    ppm = (e - a) / b["frontage_m"]
    h, w = img.shape[:2]
    if not 0 <= a < e <= w or not 0 < grade <= h or ppm < 15:
        raise ValueError("Check calibration points or image resolution")
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    raw = list(bright_frames(img, ppm, grade))
    for x, y, dx, dy, score in candidates(img[:grade], ppm):
        if grade - y - dy * 0.5 > 3.18 * ppm:
            raw.append(([x - dx // 2, y - dy // 2, dx, dy], "frame"))
    choices = []
    for box, kind in raw:
        x, y, dx, dy = box
        if not (a + 0.16 * ppm <= x < x + dx <= e - 0.16 * ppm and y >= 0):
            continue
        quality = frame_score(lum, box)
        if quality < 0.31:
            continue
        choices.append((box, kind, quality))
    distinct = []
    for item in sorted(choices, key=lambda a: -a[2]):
        (x, y, w, h), kind, quality = item
        if any(
            abs(x + w / 2 - u - m / 2) < 0.55 * ppm
            and abs(y + h / 2 - v - n / 2) < 0.65 * ppm
            for (u, v, m, n), _, _ in distinct
        ):
            continue
        distinct.append(item)
    return distinct


def assign(items, b, cal):
    a, e, grade = cal
    ppm = (e - a) / b["frontage_m"]
    slots = [(j, i) for j in range(b["storeys"] - 1) for i in range(b["bays"])]
    # Search a shared vertical scale. No assumed camera height from generated art.
    best = None
    for stretch in np.linspace(0.76, 1.27, 35):
        scores = np.zeros((len(slots), len(items) + len(slots)))
        for k, (j, i) in enumerate(slots):
            for m, ((x, y, w, h), kind, quality) in enumerate(items):
                dx = (x + w / 2 - a) / (e - a) * b["bays"] - i - 0.5
                dz = (grade - y - h / 2) / ppm - (5.58 + 2.9 * j) * stretch
                if abs(dx) < 0.43 and abs(dz) < 1.02:
                    scores[k, m] = (
                        quality
                        + 0.12
                        - (dx / 0.44) ** 2 * 0.52
                        - (dz / 1.05) ** 2 * 0.51
                    )
        slots_i, taken = linear_sum_assignment(-scores)
        total = float(scores[slots_i, taken].sum() - 0.09 * abs(stretch - 1))
        if best is not None and best[0] >= total:
            continue
        chosen = {
            k: m
            for k, m in zip(slots_i, taken)
            if m < len(items) and scores[k, m] > 0.29
        }
        best = total, chosen
    records = []
    for k, (j, i) in enumerate(slots):
        item = items[best[1][k]] if k in best[1] else None
        records.append(
            dict(
                row=j + 1,
                column=i + 1,
                source=item[1] if item else "absent",
                pixels=item[0] if item else None,
                strength=round(item[2], 4) if item else 0,
            )
        )
    return records


def division(image, records):
    """Estimate the shared sash pattern from robust brightness peaks across many frames."""
    votes = []
    lum = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for t in records:
        if not t["pixels"]:
            continue
        x, y, w, h = t["pixels"]
        a = cv2.resize(
            lum[y : y + h, x : x + w], (120, 160), interpolation=cv2.INTER_AREA
        ).astype(float)
        col = np.mean(a[12:-12, :], 0)
        row = np.mean(a[:, 12:-12], 1)

        def peak(v, u):
            i = int(len(v) * u)
            return v[i - 6 : i + 7].max() - np.median(v[14:-14])

        hits = [
            peak(col, 0.5),
            min(peak(col, 1 / 3), peak(col, 2 / 3)),
            min(peak(row, 0.25), peak(row, 0.75)),
        ]
        votes.append(hits)
    if not votes:
        return None
    one, two, rails = np.median(votes, axis=0)
    return dict(
        columns=3 if two > max(one, 26) else 2 if one > 24 else 1,
        rows=4 if rails > 28 else 2,
        support=len(votes),
        peaks=[round(float(i), 1) for i in (one, two, rails)],
    )
