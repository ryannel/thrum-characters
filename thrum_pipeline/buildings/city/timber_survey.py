"""Measure light-infill timber facades using shop corners, assumed height and contrast."""

from pathlib import Path
import argparse
import json
from time import perf_counter
import cv2
import numpy as np
from ...receipts import atomic_write_json, sha256_file

PPM = 84
HEIGHT = 13


def strips(image, config):
    """Treat each storefront as a local elevation in a stitched street panorama."""
    ratio = image.shape[1] / config["annotated_width"]
    scale = float(config["scale_assumption_m"])
    if not (3.4 <= scale <= 4.6):
        raise ValueError("Check shop height")
    landmarks = np.asarray(config["landmarks"], np.float64) * ratio
    for i, ((a, y1, g1), (b, y2, g2)) in enumerate(zip(landmarks, landmarks[1:]), 1):
        if str(i) in config.get("overrides", {}):
            y1, g1, y2, g2 = np.asarray(config["overrides"][str(i)]) * ratio
        if not (
            0 <= a < b <= image.shape[1]
            and 0 < y1 < g1 <= image.shape[0]
            and 0 < y2 < g2 <= image.shape[0]
        ):
            raise ValueError("Supply ordered [x, fascia, grade] anchors")
        width = 2 * (b - a) * scale / (g1 + g2 - y1 - y2)
        w = round(width * PPM)
        h = HEIGHT * PPM
        if not 3.9 <= width <= 14:
            raise ValueError("Check lot width")
        t = (np.arange(w, dtype=np.float32) + 0.5) / w
        col = (a * (1 - t) + b * t).astype(np.float32)
        grade = g1 * (1 - t) + g2 * t
        band = y1 * (1 - t) + y2 * t
        z = (h - np.arange(h, dtype=np.float32) - 0.5)[:, None] / PPM
        row = (grade - z * (grade - band) / scale).astype(np.float32)
        yield cv2.remap(
            image,
            np.broadcast_to(col, row.shape),
            row,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )


def runs(mask):
    gradient = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(gradient == 1)[0], np.where(gradient == -1)[0]))


def peaks(gray, band):
    edges = cv2.Canny(gray, 52, 136)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 360, 35, minLineLength=PPM * 0.87, maxLineGap=0.217 * PPM
    )
    result = []
    if lines is None:
        return result
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        x1, x2 = x1 / PPM, x2 / PPM
        z1, z2 = HEIGHT - y1 / PPM, HEIGHT - y2 / PPM
        if (
            x1 >= x2
            or min(z1, z2) < band + 1.93
            or not 0.42 < abs((z2 - z1) / (x2 - x1)) < 1.38
        ):
            continue
        result.append(tuple(round(float(k), 3) for k in (x1, z1, x2, z2)))
    return result


def gable(gray, grade, towers=False):
    """Choose a pair of opposed roof slopes with substantial continuous support."""
    edges = peaks(gray, grade)
    w = gray.shape[1] / PPM
    front = w * 0.61 if towers else w
    best = (-100, None)
    for x1, z1, x2, z2 in edges:
        a = (z2 - z1) / (x2 - x1)
        if a < 0.535 or x2 - x1 < front * 0.246:
            continue
        for x3, z3, x4, z4 in edges:
            b = (z3 - z4) / (x4 - x3)
            if b < 0.535 or abs(a - b) > 0.39 or x4 - x3 < front * 0.246:
                continue
            u = (z3 + b * x3 - z1 + a * x1) / (a + b)
            apex = z1 + (u - x1) * a
            low = apex - (a + b) * front * 0.25
            delta = abs(u - w * 0.5)
            if not (
                delta < front * 0.12
                and grade + 3.47 < apex < grade + 8.8
                and grade + 1.85 < low < grade + 5.25
            ):
                continue
            score = (
                (x2 - x1 + x4 - x3) / front
                - abs(a - b) * 0.42
                - delta / front * 0.79
                - (abs(x2 - u) + abs(x3 - u)) / front * 0.28
            )
            if score > best[0]:
                best = (
                    score,
                    (round(float(low), 3), round(float(apex), 3), round(float(u), 3)),
                )
    if best[0] < 0.36:
        return None
    return best[1]


def light_bays(gray, grade):
    lo = round((HEIGHT - grade) * PPM)
    sample = gray[lo - round(2.19 * PPM) : lo - round(0.37 * PPM)]
    bars = [
        (int(a), int(b))
        for a, b in runs((sample < 66).mean(0) > 0.855)
        if b - a > 0.046 * PPM
    ]
    gaps = []
    for (_, b), (c, _) in zip(bars, bars[1:]):
        if c - b < 0.37 * PPM:
            continue
        width = (c - b) / PPM
        active = sample[
            round(0.15 * len(sample)) : round(0.93 * len(sample)), b + 3 : c - 3
        ]
        mid = float(np.median(active))
        edge = float((np.abs(np.diff(active.astype(float), axis=1)) > 18).mean())
        if width > 0.84 and (mid < 179 or edge > 0.097):
            gaps.append((b, c))
        elif mid < 129 and edge > 0.023 and (0.44 < width < 0.84):
            gaps.append((b, c))
    # A dark glazed bay can absorb the posts at both edges. Require a wide,
    # mostly shaded component and keep it separate for review.
    strip = gray[lo - round(1.48 * PPM) : lo - round(0.43 * PPM)]
    fill = cv2.blur(
        ((strip < 139).mean(0)).astype(np.float32)[None, :], (round(0.31 * PPM), 1)
    )[0]
    recovered = []
    for a, b in runs(fill > 0.57):
        if (b - a) > 1.24 * PPM and not any(min(y, b) - max(x, a) > 0 for x, y in gaps):
            gaps.append((int(a) + 10, int(b) - 10))
            recovered.append(gaps[-1])
    return bars, sorted(gaps), recovered


def beams(gray, grade):
    out = []
    for a, b in runs((gray < 77).mean(1) > 0.75):
        z = HEIGHT - (a + b) * 0.5 / PPM
        if grade + 0.09 < z < grade + 4.41 and 0.05 * PPM <= b - a <= 0.4 * PPM:
            out.append(round(float(z), 3))
    return sorted(out)


def measure(crop, band, art, ident):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    w = gray.shape[1] / PPM
    towers = bool(art.get("towers"))
    peak = gable(gray, band, towers)
    bars, gaps, recovered = light_bays(gray, band)
    rails = beams(gray, band)

    def closest(goal, default, tolerance):
        choice = min(rails, key=lambda z: abs(z - goal), default=default)
        return choice if abs(choice - goal) < tolerance else default

    eave = peak[0] if peak else closest(band + 2.51, band + 2.55, 0.46)
    head = closest(band + 1.94, band + 2.02, 0.37)
    sill = max(band + 0.246, closest(band + 0.275, band + 0.242, 0.23) + 0.103)
    if towers:
        head = band + 2.886
        sill = band + 0.585
    windows = []
    flagged = []
    post_data = []
    for a, b in bars:
        mid = (a + b) * 0.5 / PPM
        if mid > 0.067 and mid < w - 0.067:
            post_data.append(
                [round(mid, 3), round(min(0.242, max(0.096, (b - a) / PPM)), 3)]
            )
    # Narrow lights are credible within a tower and in adjacent mullioned groups.
    # An isolated narrow patch on the perimeter is often crossed decorative wood.
    if towers:
        for (_, a), (b, _) in zip(bars, bars[1:]):
            if a / PPM > w * 0.85 and b - a > 0.55 * PPM and (a, b) not in gaps:
                gaps.append((a, b))
    for a, b in sorted(gaps):
        if (
            b - a < 0.838 * PPM
            and not towers
            and not any(
                min(abs(c - b), abs(a - d)) < 0.25 * PPM
                for c, d in gaps
                if (c, d) != (a, b)
            )
        ):
            flagged.append(dict(reason="isolated narrow panel", range_px=[a, b]))
            continue
        if (a, b) in recovered:
            flagged.append(dict(reason="dark glass merged with trim", range_px=[a, b]))
        width = (b - a) / PPM
        windows.append(
            [
                round((a + b) * 0.5 / PPM, 3),
                round(sill, 3),
                round(width, 3),
                round(head - 0.078 - sill, 3),
            ]
        )
    # A conservative test for a horizontal attic light below the roof peak.
    attic = None
    if peak and not towers:
        left, top, center = peak
        start = round((HEIGHT - top + 0.95) * PPM)
        strip = gray[
            start : round((HEIGHT - top + 2.33) * PPM),
            round((center - 0.55) * PPM) : round((center + 0.55) * PPM),
        ]
        neutral = ((strip > 73) & (strip < 179)).mean(1)
        regions = runs(
            cv2.blur(neutral[:, None].astype(np.float32), (1, 7)).ravel() > 0.58
        )
        a, b = max(regions, key=lambda pair: pair[1] - pair[0], default=(0, 0))
        if 0.305 < (b - a) / PPM < 1.02:
            aw = round(min(w * 0.335, 1.966), 3)
            attic = [
                round(center, 3),
                round(float(HEIGHT - (start + b) / PPM) - 0.04, 3),
                aw,
                round(float((b - a) / PPM) + 0.08, 3),
            ]
    g = None
    if peak:
        g = dict(
            center=peak[2], apex=peak[1], span=round(w * (0.61 if towers else 1), 3)
        )
    return dict(
        id=ident,
        width=round(w, 3),
        band=band,
        eave=round(float(eave), 3),
        gable=g,
        posts=post_data,
        rails=rails,
        floors=[windows],
        attic=attic,
    ), flagged


def project(lot, image):
    band = lot["band"]

    def point(x, z):
        return round(x * PPM), round((HEIGHT - z) * PPM)

    def line(a, b, color, sz=4):
        cv2.line(image, point(*a), point(*b), color, sz, cv2.LINE_AA)

    for x, w in lot["posts"]:
        line((x, band), (x, lot["eave"]), (19, 155, 255))
    g = lot["gable"]
    if g:
        left = 0.5 * (lot["width"] - g["span"])
        for x in (left, lot["width"] - left):
            line((x, lot["eave"]), (g["center"], g["apex"]), (244, 157, 46), 7)
    for x, z, w, h in lot["floors"][0] + ([lot["attic"]] if lot["attic"] else []):
        cv2.rectangle(
            image,
            point(x - w / 2, z),
            point(x + w / 2, z + h),
            (31, 234, 96),
            5,
            cv2.LINE_AA,
        )
    for x in (0, lot["width"]):
        line((x, 0), (x, band), (223, 178, 38), 6)
    return image


def describe(anchors, style, out):
    started = perf_counter()
    config = json.loads(anchors.read_text())
    source = anchors.parent / config["source"]
    if config["source_sha256"] != sha256_file(source):
        raise ValueError("Controls do not belong to this photograph")
    image = cv2.imread(str(source))
    band = config["scale_assumption_m"]
    parts = []
    overlay = []
    lots = []
    reviews = []
    art = json.loads(style.read_text())["lots"]
    for j, (crop, item) in enumerate(zip(strips(image, config), art, strict=True)):
        lot, flagged = measure(crop, band, item, f"T{j + 1:02}")
        lots.append(lot)
        reviews.extend(dict(lot=lot["id"], **row) for row in flagged)
        parts.append(crop)
        overlay.append(project(lot, crop.copy()))
        print(
            lot["id"], lot["width"], lot["gable"], lot["attic"], len(lot["floors"][0])
        )
    out.mkdir(exist_ok=True, parents=True)
    stats = dict(
        seconds=round(perf_counter() - started, 4),
        lots=len(lots),
        posts=sum(len(lot["posts"]) for lot in lots),
        openings=sum(len(lot["floors"][0]) for lot in lots),
        attics=sum(lot["attic"] is not None for lot in lots),
        gables=sum(lot["gable"] is not None for lot in lots),
        review=reviews,
    )
    layout = dict(
        family="timber",
        lots=lots,
        length=round(sum(lot["width"] for lot in lots), 3),
        anchors_sha256=sha256_file(anchors),
        source_sha256=config["source_sha256"],
        style_sha256=sha256_file(style),
        credit=config["credit"],
        link=config["link"],
        license_url=config.get("license_url"),
    )
    atomic_write_json(out / "measurements.json", layout)
    atomic_write_json(out / "assessment.json", stats)
    cv2.imwrite(str(out / "elevation.png"), np.hstack(parts))
    cv2.imwrite(str(out / "survey.png"), np.hstack(overlay))
    print(stats)
    return layout


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("anchors", type=Path)
    p.add_argument("style", type=Path)
    p.add_argument("out", type=Path)
    describe(**vars(p.parse_args()))
