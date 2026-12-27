"""Warp one or more calibrated facade views to the same metric plane."""

from pathlib import Path
import argparse
import json
import cv2
import numpy as np
from ...receipts import atomic_write_json, sha256_file
from .survey import run


def rectify(calibration, out):
    config = json.loads(calibration.read_text())
    length, height, band, ppm = (config[k] for k in ("length", "height", "band", "ppm"))
    w, h = round(length * ppm), round(height * ppm)
    if min(w, h) < 50 or w * h > 20_000_000 or not 0 < band < height:
        raise ValueError("Check facade dimensions and sampling rate")
    out.mkdir(exist_ok=True, parents=True)
    pixels = np.full((h, w, 3), 255, np.uint8)
    best = np.zeros((h, w), np.float32)
    coverage = np.zeros((h, w), np.uint16)
    records = []
    for frame in config["views"]:
        path = calibration.parent / frame["file"]
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        ih, iw = image.shape[:2]
        ratio = iw / frame.get("annotated_width", iw)
        pairs = np.array(frame["pairs"], np.float64)
        xy = pairs[:, :2] * ratio
        xz = pairs[:, 2:]
        dest = xz * [ppm, -ppm] + [0, h]
        H, _ = cv2.findHomography(xy, dest)
        if H is None:
            raise ValueError("Four well-separated coplanar landmarks required")
        valid = np.full((ih, iw), 255, np.uint8)
        for mask in frame.get("exclude", []):
            cv2.fillPoly(valid, [np.rint(np.array(mask) * ratio).astype(np.int32)], 0)
        # Prefer better-resolved, central samples. Never invent missing pixels.
        v, u = np.ogrid[:ih, :iw]
        weight = 1 - 0.4 * ((u / iw - 0.5) ** 2 + (v / ih - 0.5) ** 2)
        weight *= valid / 255
        warped = cv2.warpPerspective(image, H, (w, h), borderValue=(255, 255, 255))
        score = cv2.warpPerspective(weight.astype(np.float32), H, (w, h))
        include = score > 0.5
        use = include & (score > best)
        pixels[use] = warped[use]
        best[use] = score[use]
        coverage += include
        delta = cv2.perspectiveTransform(xy.reshape(-1, 1, 2), H).reshape(-1, 2) - dest
        records.append(
            dict(
                sha256=sha256_file(path),
                H=H.tolist(),
                anchors=len(xy),
                rms_m=float(np.sqrt((delta**2).sum(1).mean()) / ppm),
                covered_fraction=float(include.mean()),
            )
        )
    cv2.imwrite(str(out / "rectified.png"), pixels)
    cv2.imwrite(
        str(out / "coverage.png"), np.clip(coverage * 70, 0, 255).astype(np.uint8)
    )
    # The source quadrilateral already specifies ground, shop height and lot extent.
    cuts = config.get("cuts_m")
    if cuts is None:
        count = config["count"]
        strip = pixels[max(0, round(h - 10 * ppm)) : round(h - band * ppm)]
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
        rgb = cv2.blur(strip.astype(np.float32), (round(0.7 * ppm), round(1.0 * ppm)))
        q = round(0.5 * ppm)
        contrast = np.linalg.norm(
            np.roll(rgb, q, 1) - np.roll(rgb, -q, 1), axis=2
        ).mean(0)
        step = max(1, round(0.09 * ppm))
        seam = (
            contrast * 0.9
            + (gray < 85).mean(0) * 75
            + np.abs(np.roll(gray, step, 1) - np.roll(gray, -step, 1)).mean(0)
        )
        pitch = w / count
        cuts = [0]
        for j in range(1, count):
            x = j * pitch
            group = np.arange(round(x - 0.26 * pitch), round(x + 0.26 * pitch))
            cuts.append(
                int(group[np.argmax(seam[group] - 340 * ((group - x) / pitch) ** 2)])
            )
        cuts.append(w)
    else:
        cuts = [round(x * ppm) for x in cuts]
    coords = dict(cuts=cuts, band=round(h - ppm * band), grade=h)
    result = dict(
        views=records,
        covered_fraction=float((coverage > 0).mean()),
        repeated_fraction=float((coverage > 1).mean()),
        **coords,
    )
    atomic_write_json(out / "rectification.json", result)
    return run(
        out / "rectified.png",
        out,
        config["count"],
        length,
        coords,
        config.get("detector", "frames"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("out", type=Path)
    rectify(**vars(p.parse_args()))
