"""Measure a rectified high street with dark sash windows above shopfronts."""

from pathlib import Path
import argparse
from time import perf_counter
import cv2
import numpy as np
from ...receipts import atomic_write_json, sha256_file


def envelope(image, count):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # Longest dark horizontal band locates neighbouring shopfronts.
    hits = (gray < 143).mean(axis=1) > 0.56
    spans = np.diff(np.r_[0, hits.astype(int), 0])
    start, end = max(
        zip(np.where(spans > 0)[0], np.where(spans < 0)[0]),
        key=lambda p: p[1] - p[0],
        default=(0, 0),
    )
    if end - start < h * 0.06:
        raise ValueError(
            "No continuous band of shopfronts. Supply a rectified elevation or a measured layout."
        )
    roof = max(0, start - round(h * 0.29))
    mask = (gray[roof:start] < 231).mean(axis=0) > 0.55
    columns = np.flatnonzero(mask)
    if len(columns) < w * 0.5:
        raise ValueError("Incomplete street envelope")
    lo, hi = int(columns[0]), int(columns[-1] + 1)
    pitch = (hi - lo) / count
    strip = gray[roof:end].astype(float)
    step = max(1, round(0.015 * pitch))
    contrast = np.abs(np.roll(strip, step, 1) - np.roll(strip, -step, 1)).mean(0)
    seam = (strip < 80).mean(0) * 45 + contrast
    cuts = [lo]
    for i in range(1, count):
        x = lo + pitch * i
        ix = np.arange(round(x - 0.21 * pitch), round(x + 0.21 * pitch))
        cuts.append(int(ix[np.argmax(seam[ix] - 1100 * ((ix - x) / pitch) ** 2)]))
    return cuts + [hi], int(start), int(end)


def detect(image, cuts, band, grade, length):
    b, g, r = cv2.split(image.astype(np.int16))
    mask = ((r - b < 20) & (r + g + b < 426)).astype(np.uint8)
    scale = (cuts[-1] - cuts[0]) / length
    for op, metres in [(cv2.MORPH_OPEN, 0.06), (cv2.MORPH_CLOSE, 0.15)]:
        n = max(1, round(metres * scale))
        mask = cv2.morphologyEx(mask, op, np.ones((n, n), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for x, y, w, h, area in stats[1:].tolist():
        if (
            0.52 < w / scale < 2.1
            and 0.85 < h / scale < 2.7
            and h > 0.86 * w
            and area > 0.63 * w * h
            and y + h < band
            and y > grade - scale * 13.4
        ):
            candidates.append((x, y, w, h))
    return scale, candidates


def measure(image, count, length, calibration=None, detector="glass"):
    if (
        count < 1
        or count > 100
        or not 1 <= length <= 500
        or not 3.5 <= length / count <= 20
    ):
        raise ValueError("Positive lot count and street length required")
    if calibration:
        cuts, band, grade = (calibration[k] for k in ("cuts", "band", "grade"))
    else:
        cuts, band, grade = envelope(image, count)
    if (
        len(cuts) != count + 1
        or any(b <= a for a, b in zip(cuts, cuts[1:]))
        or not 0 <= band < grade <= image.shape[0]
        or not 0 <= cuts[0] < cuts[-1] <= image.shape[1]
    ):
        raise ValueError("Invalid annotated boundaries")
    if detector == "frames":
        from .frames import frames

        scale, candidates = frames(image, cuts, band, grade, length)
    elif detector == "glass":
        scale, candidates = detect(image, cuts, band, grade, length)
    else:
        raise ValueError("Detector must be glass or frames")
    overlay = image.copy()
    lots = []
    for i, (left, r) in enumerate(zip(cuts, cuts[1:])):
        if r - left < 4 * scale:
            raise ValueError(
                "Check lot cuts: each frontage must span at least four metres"
            )
        boxes = [
            (x, y, w, h)
            for x, y, w, h in candidates
            if left + scale * 0.23 < x and x + w < r - scale * 0.23
        ]
        rows = []
        for box in sorted(boxes, key=lambda b: -b[1] - b[3] / 2):
            x, y, w, h = box
            if not rows or abs(y + h / 2 - rows[-1][0]) > scale * 0.8:
                rows.append([y + h / 2, []])
            rows[-1][1].append(box)
        # Separate full residential floors from smaller attic dormers.
        floors = []
        for _, row in rows:
            if len(row) < 2:
                continue
            lights = []
            for x, y, w, h in sorted(row):
                lights.append(
                    [
                        round((x + w / 2 - left) / scale, 3),
                        round((grade - y - h) / scale, 3),
                        round(w / scale, 3),
                        round(h / scale, 3),
                    ]
                )
                cv2.rectangle(overlay, (x, y), (x + w, y + h), (95, 238, 93), 4)
            floors.append(lights)
        if not floors:
            raise ValueError(
                f"No repeated upper windows in lot {i + 1}. Review segmentation."
            )
        lots.append(
            dict(id=f"M{i + 1:02}", width=round((r - left) / scale, 3), floors=floors)
        )
        cv2.line(overlay, (left, grade), (left, 50), (235, 151, 35), 4)
        cv2.putText(
            overlay,
            f"{i + 1:02} / {1 + len(floors)}F",
            (left + 25, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.35,
            (80, 57, 38),
            3,
            cv2.LINE_AA,
        )
    cv2.line(overlay, (cuts[-1], grade), (cuts[-1], 50), (235, 151, 35), 4)
    cv2.line(overlay, (cuts[0], grade), (cuts[-1], grade), (235, 151, 35), 4)
    return dict(
        cuts=cuts, band=band, grade=grade, px_per_m=scale, lots=lots, detector=detector
    ), overlay


def run(image, out, count=6, length=42.0, calibration=None, detector="glass"):
    start = perf_counter()
    pixels = cv2.imread(str(image))
    if pixels is None:
        raise ValueError(f"Cannot open {image}")
    result, overlay = measure(pixels, count, length, calibration, detector)
    elapsed = perf_counter() - start
    result.update(source_sha256=sha256_file(image), length=length)
    atomic_write_json(out / "measurements.json", result)
    cv2.imwrite(str(out / "survey.png"), overlay)
    print(
        round(elapsed, 3),
        result["cuts"],
        result["grade"],
        [(left["width"], list(map(len, left["floors"]))) for left in result["lots"]],
    )
    return result


if __name__ == "__main__":
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--length", type=float, default=42.0)
    p.add_argument("--detector", choices=("glass", "frames"), default="glass")
    p.add_argument("--calibration", type=lambda s: json.loads(Path(s).read_text()))
    run(**vars(p.parse_args()))
