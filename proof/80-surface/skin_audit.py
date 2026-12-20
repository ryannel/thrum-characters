"""Paired measurements on identical source coordinates, before both map requests."""

import cv2
import numpy as np
from PIL import Image
from atlas import location, read, save, sha, HERE
from turnaround.capture import plate
from turnaround.check import detect
from turnaround.skin_pass import LIDS


def strips(img, points):
    """Report L* above the lid, relative to nearby forehead in this camera.

    A broad skin shift changes the median. A small pale patch changes the
    upper tail. Exclude the pixels inside the opening from the line test.
    """
    lab = cv2.cvtColor(np.array(img).astype("f") / 255, cv2.COLOR_RGB2LAB)[:, :, 0]
    scale = max(np.linalg.norm(points[k[0]] - points[k[8]]) for k in LIDS)
    radius = max(1, round(scale / 180))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    thin = cv2.morphologyEx(lab, cv2.MORPH_BLACKHAT, kernel)
    result = []
    for lid in LIDS:
        p = points[list(lid)]
        w = np.linalg.norm(p[0] - p[8])
        if w < 0.45 * scale:
            continue
        x, y = np.mean(p, axis=0)
        x0, x1 = int(x - 0.48 * w), int(x + 0.48 * w)
        top = points[lid[12], 1]

        def band(a, b):
            sample = lab[int(top - b * scale) : int(top - a * scale), x0:x1]
            return np.median(sample, axis=0)

        luminance = band(0.43, 0.75)
        forehead = band(0.98, 1.30)
        shape = lab.shape
        mask = cv2.fillConvexPoly(
            np.zeros(shape, "uint8"), cv2.convexHull(np.rint(p).astype("i")), 1
        )
        dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        zone = (dist >= 2 * radius) & (dist < 0.13 * scale)
        if not len(forehead) or not zone.any():
            continue
        change = luminance - forehead
        result.append(
            dict(
                browL=float(np.median(luminance)),
                foreheadL=float(np.median(forehead)),
                deltaMedianL=float(np.median(change)),
                deltaP90L=float(np.percentile(change, 90)),
                lidLineP99=float(np.percentile(thin[zone], 99)),
                samples=int(zone.sum()),
            )
        )
    return result


def audit(name, seed):
    root = location(name, seed, "clean") / "colour"
    base = root / "generated"
    original = plate(base)
    prepared = plate(root)
    report = read(root / "sheet.json")
    if sha(original) != report["source"] or sha(prepared) != report["sha256"]:
        raise ValueError("Different source")
    doc = dict(
        source=sha(original),
        prepared=sha(prepared),
        method=report["process"],
        program=report["program"],
        views={},
    )
    with Image.open(original) as a, Image.open(prepared) as b:
        for i, k in ((0, "front"), (1, "left45"), (7, "right45")):
            crop = report["cells"][i]["crop"]
            src, dst = [v.crop(crop).convert("RGB") for v in (a, b)]
            pose = detect([np.array(src)])[0]
            if pose is None:
                continue
            doc["views"][k] = dict(
                crop=crop,
                original=strips(src, pose.landmarks),
                prepared=strips(dst, pose.landmarks),
            )
    save(HERE / "transfer" / name / (str(seed) + "-skin.json"), doc)
    print(name, doc["views"]["front"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--seed", type=int, default=137)
    args = parser.parse_args()
    for name in args.names:
        audit(name, args.seed)
