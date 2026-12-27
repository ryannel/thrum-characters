"""Fit repeated sash bays to registered evidence. Never count inferred frames as observed."""

from statistics import median

import cv2
import numpy as np


# Bands represent the range allowed by the local shop-house kit.
BANDS = ((4.94, 6.64), (7.22, 9.86), (10.2, 12.58))


def box_coverage(count, x, z, w, h, ppm):
    height = len(count)
    data = count[
        max(0, round(height - ppm * (z + h / 2))) : round(height - ppm * (z - h / 2)),
        max(0, round(ppm * (x - w / 2))) : round(ppm * (x + w / 2)),
    ]
    return float((data > 0).mean()) if data.size else 0.0


def measure(config, count, observations):
    scale = config["ppm"]
    detected = []
    for method, rows in observations.items():
        for u, v, w, h, score in rows:
            x = (u + 0.5) / scale
            z = (len(count) - v - 0.5) / scale
            width, height = w / scale, h / scale
            index = next((k for k, (a, b) in enumerate(BANDS) if a <= z <= b), None)
            if index is None or not (0.54 < width < 1.65 and 1.01 < height < 2.31):
                continue
            area = box_coverage(count, x, z, width, height, scale)
            # A dark connected component measures the glass, inside the frame.
            if method == "glass":
                width += 0.107
                height += 0.107
            detected.append(
                dict(
                    method=method,
                    x=x,
                    z=z,
                    w=width,
                    h=height,
                    area=area,
                    floor=index,
                    score=min(1.0, score / (5.5 if method == "frames" else 1)),
                )
            )
    return detected


def columns(left, r, predictions, n):
    """Match both detectors independently to each slot of each candidate grid."""
    width = r - left
    pitch = width / (n + 0.16)
    slots = {}
    for j in range(n):
        goal = left + pitch * (j + 0.58)
        for k in range(3):
            evidence = []
            for method in ("frames", "glass"):
                hits = [
                    d
                    for d in predictions
                    if d["method"] == method
                    and d["floor"] == k
                    and abs(d["x"] - goal) < min(0.61, 0.33 * pitch)
                ]
                if hits:
                    evidence.append(
                        max(
                            hits,
                            key=lambda d: (
                                d["score"] - 0.8 * abs(d["x"] - goal) + d["area"]
                            ),
                        )
                    )
            if not evidence:
                continue
            x, z, w, h = [
                median(d[key] for d in evidence) for key in ("x", "z", "w", "h")
            ]
            if len(evidence) == 2 and abs(evidence[0]["h"] - evidence[1]["h"]) > 0.38:
                # A partially masked inner pane may be much shorter than the frame.
                w, h = evidence[0]["w"], evidence[0]["h"]
                x, z = evidence[0]["x"], evidence[0]["z"]
            slots[k, j] = dict(
                x=x,
                z=z,
                w=w,
                h=h,
                support=[d["method"] for d in evidence],
                deviation=abs(x - goal),
            )
    upper = sum((2, j) in slots for j in range(n))
    # A lone rooftop light is insufficient to establish an entire storey.
    levels = (
        3
        if upper >= 2
        and sum((1, j) in slots and (2, j) in slots for j in range(n)) >= 1
        else 2
    )
    slots = {k: v for k, v in slots.items() if k[0] < levels}
    score = (
        sum(
            2.6 - 0.9 * d["deviation"] + 0.35 * len(d["support"])
            for d in slots.values()
        )
        - n * levels
    )
    return dict(n=n, levels=levels, slots=slots, score=score)


def infer(config, count, observations):
    ppm = config["ppm"]
    cuts = config["cuts_m"]
    predictions = measure(config, count, observations)
    lots = []
    records = []
    issues = []
    for i, (left, r) in enumerate(zip(cuts, cuts[1:])):
        key = f"M{i + 1:02}"
        width = r - left
        local = [d for d in predictions if left + 0.51 < d["x"] < r - 0.51]
        options = [columns(left, r, local, n) for n in (2, 3)]
        choice = max(options, key=lambda o: o["score"])
        n, levels, slots = (choice[k] for k in ("n", "levels", "slots"))
        valid = (
            len(slots) >= 3
            and len({k for k, j in slots}) >= 2
            and len({j for k, j in slots}) == n
        )
        if not valid:
            issues.append(
                dict(lot=key, cause="insufficient support for repeated rows or columns")
            )
            continue
        if abs(options[0]["score"] - options[1]["score"]) < 1.3:
            issues.append(dict(lot=key, cause="ambiguous bay count"))
        centers = [
            median(row["x"] for (k, c), row in slots.items() if c == j)
            for j in range(n)
        ]
        widths = [
            np.clip(
                median(row["w"] for (k, c), row in slots.items() if c == j), 0.75, 1.34
            )
            for j in range(n)
        ]
        levels_z = []
        heights = []
        for k in range(levels):
            band = [row for (idx, j), row in slots.items() if idx == k]
            z = median(row["z"] for row in band) if band else (5.79 + 2.99 * k)
            h = np.clip(
                median(row["h"] for row in band) if band else 1.71 - 0.126 * k,
                1.17,
                1.98,
            )
            low = levels_z[-1] + 2.69 if k else 4.7
            high = levels_z[-1] + 3.47 if k else 5.41
            levels_z.append(np.clip(z - h / 2, low, high))
            heights.append(h)
        floors = []
        for k in range(levels):
            h = (
                min(heights[k], levels_z[k + 1] - levels_z[k] - 1.16)
                if k + 1 < levels
                else heights[k]
            )
            row = []
            for j in range(n):
                z = levels_z[k]
                x = centers[j]
                w = widths[j]
                box = [round(float(t), 3) for t in (x - left, z, w, h)]
                row.append(box)
                known = box_coverage(count, x, z + h / 2, w, h, ppm)
                source = slots.get((k, j))
                observed = False
                raw = None
                if source:
                    raw = [
                        round(float(t), 3)
                        for t in (
                            source["x"] - left,
                            source["z"] - source["h"] / 2,
                            source["w"],
                            source["h"],
                        )
                    ]
                    observed = (
                        known >= 0.84
                        and abs(x - source["x"]) < 0.28
                        and abs(z + h / 2 - source["z"]) < 0.34
                    )
                if not observed:
                    state = "inferred"
                elif (
                    len(source["support"]) == 1
                    or known < 0.98
                    or max(abs(a - b) for a, b in zip(raw, box)) > 0.28
                ):
                    state = "review"
                else:
                    state = "observed"
                records.append(
                    dict(
                        lot=key,
                        offset=left,
                        floor=k + 1,
                        bay=j + 1,
                        source=raw,
                        support=source["support"] if source else [],
                        fit=box,
                        known=round(known, 4),
                        state=state,
                    )
                )
            floors.append(row)
        lots.append(dict(id=key, width=round(width, 3), floors=floors))
    return dict(lots=lots, issues=issues, openings=records, count=len(cuts) - 1)


def mark(pixels, config, report):
    colors = {
        "observed": (86, 214, 106),
        "review": (38, 180, 251),
        "inferred": (168, 77, 222),
    }
    image = pixels.copy()
    ppm = config["ppm"]
    size = max(2, round(ppm * 0.05))
    for k in config["cuts_m"]:
        cv2.line(
            image,
            (round(k * ppm), 0),
            (round(k * ppm), len(image) - 1),
            (202, 145, 62),
            size,
        )
    for row in report["openings"]:
        x, z, w, h = row["fit"]
        u, v = (x + row["offset"]) * ppm, len(image) - z * ppm
        a, b = (
            (round(u - w * ppm / 2), round(v - h * ppm)),
            (round(u + w * ppm / 2), round(v)),
        )
        color = colors[row["state"]]
        cv2.rectangle(image, a, b, color, size)
        if row["state"] == "inferred":
            cv2.line(image, a, b, color, size)
            cv2.line(image, (a[0], b[1]), (b[0], a[1]), color, size)
    return image
