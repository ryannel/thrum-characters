"""Plan corrective facade photos from actual coverage gaps and approximate kerb depth."""

import argparse
from pathlib import Path
import json
import cv2
import numpy as np
from ...receipts import atomic_write_json, sha256_file
from .observe import register


def frustum(position, target, points, lens=25, ratio=0.724):
    forward = np.subtract(target, position)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    delta = points - np.asarray(position)
    depth = delta @ forward
    u = (delta @ right) / np.maximum(0.001, depth) * lens / 18
    v = (delta @ up) / np.maximum(0.001, depth) * lens / 18 / ratio
    return depth, u, v


def obstacles(config, root, frames, kerb, ppm):
    """Approximate masked silhouettes on one plane at the kerb, without photo matching."""
    H, W = round(config["height"] * ppm), round(config["length"] * ppm)
    # Masks cover different visible sections. Union only source pixels that
    # were actually on screen. Reject poses too close for this approximation.
    world = np.zeros((H, W), np.uint8)
    for registration in frames:
        metadata = config["views"][registration["index"] - 1]
        x, y, z = metadata["position"]
        if -y < kerb + 1:
            raise ValueError("Planning requires calibrated cameras across the road")
        shot = cv2.imread(str(root / metadata["file"]), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        scale = (
            shot.shape[1] / metadata["annotated_width"]
            if "annotated_width" in metadata
            else 0.25
        )
        mask = np.zeros(shot.shape, np.uint8)
        for poly in metadata.get("exclude", []):
            cv2.fillPoly(mask, [np.rint(np.array(poly) * scale).astype(np.int32)], 255)
        H1 = np.array(registration["H"]) @ np.diag([4.0, 4.0, 1.0])
        f = kerb / (-y)
        S = (1 - f) * ppm / config["ppm"]
        hom = np.array(
            [[S, 0, x * f * ppm], [0, S, (config["height"] - z) * f * ppm], [0, 0, 1]]
        )
        world |= cv2.warpPerspective(mask, hom @ H1, (W, H))
    return world


def choose(config, count, obstruction, budget, kerb, ppm):
    h, w = obstruction.shape
    count = cv2.resize(count, (w, h), interpolation=cv2.INTER_NEAREST)
    gaps = count == 0
    # Prioritise the window storeys, leaving shop dressing to a separate pass.
    v, u = np.nonzero(gaps)
    points = np.column_stack(((u + 0.5) / ppm, np.zeros(len(v)), (h - v - 0.5) / ppm))
    points = points[(points[:, 2] > config["band"] + 0.28) & (points[:, 2] < 12.59)]
    remaining = np.ones(len(points), bool)
    options = []
    if not len(points):
        return []
    for target_x in np.arange(2, config["length"], 2.0):
        for distance in (9.5, 12.0, 15.0):
            for side in (-1, 1):
                for yaw in (0.72, 1.04, 1.33):
                    x = target_x + side * yaw * distance
                    if x < -5.5 or x > config["length"] + 5.5:
                        continue
                    target = [float(target_x), 0.0, 6.86]
                    eye = [float(x), -distance, 1.71]
                    depth, a, b = frustum(eye, target, points)
                    ray = np.array(eye) + (points - eye) * (1 - kerb / distance)
                    i, j = (
                        np.floor(ray[:, 0] * ppm).astype(int),
                        h - 1 - np.floor(ray[:, 2] * ppm).astype(int),
                    )
                    valid = (i >= 0) & (i < w) & (j >= 0) & (j < h)
                    hidden = np.zeros(len(ray), bool)
                    hidden[valid] = obstruction[j[valid], i[valid]] > 0
                    # Stay clear of lens edges. Penalise grazing and distant rays.
                    cosine = distance / np.sqrt((points[:, 0] - x) ** 2 + distance**2)
                    visible = (
                        (abs(a) < 0.89) & (abs(b) < 0.9) & (cosine > 0.485) & ~hidden
                    )
                    gain = (
                        visible
                        * (0.65 + 0.35 * cosine)
                        * np.minimum(1, 21 / depth.clip(0.1))
                    )
                    options.append((eye, target, visible, gain))
    selected = []
    for step in range(budget):
        index = int(np.argmax([np.sum(g * remaining) for _, _, _, g in options]))
        eye, target, visible, _ = options[index]
        new = visible & remaining
        if new.sum() / ppm**2 < 0.42:
            break
        remaining &= ~visible
        selected.append(
            dict(
                position=eye,
                target=target,
                unseen_m2=round(float(new.sum() / ppm**2), 3),
                remaining_m2=round(float(remaining.sum() / ppm**2), 3),
            )
        )
    return selected


def scout(calibration, out, ids=None, budget=2, kerb=2.6):
    config = json.loads(calibration.read_text())
    _, count, frames = register(config, calibration.parent, ids)
    ppm = 10
    obstruction = obstacles(config, calibration.parent, frames, kerb, ppm)
    proposed = choose(config, count, obstruction, budget, kerb, ppm)
    report = dict(
        calibration=sha256_file(calibration),
        input_views=[r["index"] for r in frames],
        assumed_kerb_m=kerb,
        proposed=proposed,
    )
    atomic_write_json(out, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", nargs="+", type=lambda s: int(s) - 1)
    p.add_argument("--budget", type=int, default=2)
    p.add_argument("--kerb", type=float, default=2.6)
    print(scout(**vars(p.parse_args())))
