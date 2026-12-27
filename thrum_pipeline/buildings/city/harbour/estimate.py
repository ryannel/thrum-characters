"""Propose a regular wall grid while retaining weak, moved and missing observations."""

import cv2
import numpy as np
from .detect import MIN_SCORE
from .party import samples


def cluster(rows):
    if not len(rows):
        return []
    chosen = rows[np.argsort(rows[:, 1])]
    return [
        g[np.argsort(g[:, 0])]
        for g in np.split(chosen, np.where(np.diff(chosen[:, 1]) > 0.86)[0] + 1)
    ]


def score_surface(image, plate, windows, colour, start, end):
    _, lab, mask = samples(image, plate, windows, (0, plate.top))
    tone = cv2.cvtColor(
        (colour.astype(np.float32) / 255)[None, None], cv2.COLOR_BGR2LAB
    )[0, 0]
    sub = slice(round((start + 0.15) * plate.ppm), round((end - 0.15) * plate.ppm))
    near = (np.linalg.norm(lab[:, sub] - tone, axis=2) < 19) * mask[:, sub]
    support = mask[:, sub].sum(axis=1)
    points = near.sum(axis=1)

    def fraction(z):
        k = round((plate.top - z) * plate.ppm)
        span = slice(max(0, k - round(plate.ppm * 0.35)), k + round(plate.ppm * 0.35))
        return float(points[span].sum() / max(1, support[span].sum()))

    return fraction


def distribution(image, plate, group):
    values = []
    for x, z, w, h, p in group:
        a, b = round((x - w * 0.59) * plate.ppm), round((x + w * 0.59) * plate.ppm)
        u, v = (plate.top - z) * plate.ppm, h * plate.ppm
        pixels = image[max(0, round(u - 0.56 * v)) : round(u + 0.56 * v), max(0, a) : b]
        if pixels.size:
            values.append(
                np.percentile(
                    cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY), [8, 28, 58, 80, 88, 96]
                )
            )
    return np.median(values, axis=0) if values else np.zeros(6)


def classify(candidates, support):
    x, z, w, h, p = candidates.T
    valid = (z > 4) & (p > 0.22) & (w > 0.38) & (w < 2.1) & (h > 0.71) & (h < 3.0)
    groups = cluster(candidates[valid])
    first = next(
        (i for i, g in enumerate(groups) if len(g) >= 2 and g[:, 4].mean() > 0.38), None
    )
    if first is None or np.median(groups[first][:, 1]) > 7.8:
        raise ValueError("No reliable first floor")
    body = [groups[first]]
    roof = []
    for g in groups[first + 1 :]:
        ctr = np.median(g[:, 1])
        prev = np.median(body[-1][:, 1])
        dz = ctr - prev
        base = body[0]
        if dz < 1.97:
            continue
        aligned = np.min(np.abs(g[:, 0, None] - base[:, 0]), axis=1) < 0.64
        if (
            not roof
            and len(g) >= 2
            and 2.03 <= dz <= 4.54
            and np.mean(g[:, 4]) > 0.38
            and (
                (
                    len(body) == 1
                    and len(g) >= 0.54 * len(base)
                    and aligned.mean() > 0.44
                )
                or (
                    support(ctr) >= 0.51
                    and aligned.sum() >= 0.7 * len(base)
                    and g[:, 4].mean() > 0.49
                )
            )
        ):
            body.append(g)
        elif dz <= 4.2:
            roof.append(g)
    return body, roof


def assignment(anchors, row):
    gap = max(1.05, float(np.median(np.diff(anchors))))
    distances = abs(row[:, 0, None] - anchors[None, :])
    result = {}
    used = set()
    for k in np.argsort(distances.ravel()):
        i, j = np.unravel_index(k, distances.shape)
        if (
            distances[i, j] <= min(0.78, gap * 0.41)
            and i not in used
            and j not in result
        ):
            result[j] = row[i]
            used.add(i)
    return result


def pack(body, a, b):
    longest = max(body, key=lambda g: (len(g), g[:, 4].mean()))
    anchors = longest[:, 0].copy()
    if len(anchors) < 2 or np.diff(anchors).min() < 0.67:
        raise ValueError("Window grid requires review")
    groups = [assignment(anchors, g) for g in body]
    anchors = np.array(
        [np.median([g[k][0] for g in groups if k in g]) for k in range(len(anchors))]
    )
    widths = [np.median(row[:, 2]) for row in body]
    gap = round(min(min(np.diff(anchors)), (b - a - 0.25) / len(anchors)), 4)
    if gap < 0.7:
        raise ValueError("Insufficient bay width")
    # Keep a jamb between windows, gutters and adjacent walls. Fit a small
    # horizontal correction across all levels instead of clipping the edge bay.
    maxwidth = min(max(widths), gap - 0.27)
    keep = maxwidth * 0.5 + 0.17
    left, right = anchors[[0, -1]]
    anchors = np.interp(
        anchors, [left, right], [max(left, a + keep), min(right, b - keep)]
    )
    floors = []
    points = []
    for n, (row, g) in enumerate(zip(body, groups, strict=True)):
        if len(g) < max(2, len(anchors) * 0.55):
            raise ValueError("Too many missing observations on one floor")
        centre = float(np.median(row[:, 1]))
        h = round(float(np.clip(np.median(row[:, 3]), 0.9, 2.4)), 3)
        w = round(float(np.clip(widths[n], 0.54, min(np.diff(anchors)) - 0.21)), 3)
        h = min(h, round(2 * (centre - 3.68), 3))
        if h < 0.84:
            raise ValueError("Opening conflicts with ground storey")
        bottom = round(centre - h * 0.5, 3)
        floors.append([])
        for j, x in enumerate(anchors):
            box = [round(float(x - a), 3), bottom, w, h]
            floors[-1].append(box)
            obs = g.get(j)
            pt = dict(level=n + 1, bay=j + 1, box=box)
            if obs is None:
                pt.update(state="inferred", flags=["unseen"])
            else:
                u, z, bw, bh, confidence = map(float, obs)
                flags = []
                if confidence < MIN_SCORE:
                    flags.append("low score")
                if max(abs(x - u), abs(centre - z), abs(w - bw), abs(h - bh)) > 0.25:
                    flags.append("fit over 25 cm")
                pt.update(
                    state="review" if flags else "observed",
                    score=round(confidence, 4),
                    measurement=[round(v, 4) for v in (u - a, z - bh * 0.5, bw, bh)],
                    flags=flags,
                )
            points.append(pt)
    return floors, points


def rooftop(roof, a, b, floors, support):
    top = max(z + h for x, z, w, h in floors[-1])
    eave = round(top + 0.52, 3)
    result = dict(eave=eave, dormers=[], gable=None, attic=None)
    if not roof:
        return result
    selected = roof[0]
    if len(selected) == 1:
        x, z, w, h, p = map(float, selected[0])
        if abs(x - 0.5 * (a + b)) < 0.2 * (b - a) and p > 0.49 and support(z) > 0.2:
            z = max(z, eave + 0.18 + h * 0.5)
            result.update(
                gable=dict(
                    center=round(x - a, 3),
                    span=round(min(b - a - 0.36, 2 * (min(x - a, b - x) - 0.14)), 3),
                    apex=round(z + h * 0.5 + 3.03, 3),
                ),
                attic=[
                    round(x - a, 3),
                    round(z - h * 0.5, 3),
                    round(min(w, 1.3), 3),
                    round(min(h, 1.68), 3),
                ],
            )
        return result
    choices = []
    for x, z, w, h, p in sorted(selected.tolist(), key=lambda v: -v[-1]):
        if not (0.30 <= p and a + 0.86 <= x <= b - 0.86 and 0.71 < h < 2.25):
            continue
        if any(abs(x - u) < 1.86 for u in choices):
            continue
        choices.append(x)
    result["dormers"] = [round(u - a, 3) for u in sorted(choices)]
    return result


def building(image, plate, windows, colour, a, b, name):
    if not 3.4 <= b - a <= 22:
        raise ValueError("Review party walls")
    candidates = windows[(windows[:, 0] > a) & (windows[:, 0] < b)]
    support = score_surface(image, plate, windows, colour, a, b)
    body, roof = classify(candidates, support)
    floors, points = pack(body, a, b)
    cap = rooftop(roof, a, b, floors, support)
    shade = distribution(image, plate, np.concatenate(body))
    # A colour estimate from one exposure is an art direction starting point.
    tint = (
        (np.power(colour[::-1].astype(float) / 255, 0.88) * 1.265 * 255 + 7)
        .clip(16, 246)
        .astype(np.uint8)
    )
    trim = "Ink" if shade[1] < 71 and shade[4] < 146 else "Ivory"
    for p in points:
        p["lot"] = name
    data = dict(id=name, width=round(b - a, 3), floors=floors, **cap)
    style = dict(wall="".join("%02x" % k for k in tint), frame=trim)
    return data, style, points
