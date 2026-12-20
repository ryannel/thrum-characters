"""Audit the colour at original resolution before requesting either map.

The measurements below are review aids. They never enter a camera or surface
fit. Thin creases can also have a large dark-line response. Inspect the crops.
"""

import argparse
import cv2
import numpy as np
from PIL import Image

from atlas import location, read, sha, save, HERE
from turnaround.capture import plate
from turnaround.check import detect

EYES = ([33, 133, 159, 145, 160, 158, 153, 144], [263, 362, 386, 374, 385, 387, 380, 373])
RIDGES = (
    [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
)
KEYS = (
    "front",
    "left45",
    "left",
    "left135",
    "rear",
    "right135",
    "right",
    "right45",
    "above",
    "below",
)


def describe(rgb, points):
    """Measure relative lightness and thin dark structure for each eye.

    Compare skin over the brow to a strip of forehead immediately above it.
    Keep local shape, luminosity and pore contrast separate.
    """
    eyes = points[np.array(EYES)]
    brows = points[np.array(RIDGES)]
    length = np.linalg.norm(eyes[:, 1] - eyes[:, 0], axis=1).max()
    xy = np.concatenate([eyes, brows], 1).reshape(-1, 2)
    lo = np.maximum([0, 0], np.floor(xy.min(0) - 0.26 * length)).astype(int)
    hi = np.minimum(rgb.shape[1::-1], np.ceil(xy.max(0) + np.array([0.26, 0.19]) * length)).astype(
        int
    )
    box = [*lo.tolist(), *hi.tolist()]
    crop = rgb[lo[1] : hi[1], lo[0] : hi[0]]
    if not crop.size:
        raise ValueError("Landmark crop outside source")
    light = cv2.cvtColor(crop.astype("f") / 255, cv2.COLOR_RGB2LAB)[:, :, 0]
    px = max(1, int(round(length / 180)))
    line = cv2.morphologyEx(
        light,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px * 2 + 1, px * 2 + 1)),
    )

    def mask(poly):
        return (
            cv2.fillConvexPoly(
                np.zeros_like(light, "uint8"), cv2.convexHull(np.rint(poly - lo).astype("i")), 1
            )
            > 0
        )

    data = []
    for lid, brow in zip(eyes, brows):
        width = np.linalg.norm(lid[1] - lid[0])
        if width < 0.25 * length:
            continue
        region = mask(lid)
        outer = cv2.distanceTransform(np.uint8(~region), cv2.DIST_L2, 5)
        zone = (outer >= 2 * px) & (outer < length * 0.13)
        local = mask(brow)
        higher = mask(brow + [0, -0.24 * length])
        if not (zone.any() and local.any() and higher.any()):
            continue
        data.append(
            dict(
                lidLineP99=float(np.percentile(line[zone], 99)),
                ridgeLineP99=float(np.percentile(line[local], 99)),
                ridgeMinusForeheadL=float(np.median(light[local]) - np.median(light[higher])),
            )
        )
    return dict(crop=box, sides=data)


def inspect(folder):
    source = plate(folder)
    report = read(folder / "review.json")
    if sha(source) != report["sha256"]:
        raise ValueError("Different source")
    target = folder / "detail"
    target.mkdir(exist_ok=True)
    observations = {}
    with Image.open(source) as im:
        for i in [0, 1, 2, 6, 7, 8, 9]:
            img = im.crop(report["cells"][i]["crop"]).convert("RGB")
            rgb = np.asarray(img)
            pose = detect([rgb])[0]
            key = KEYS[i]
            if pose is None:
                observations[key] = None
                continue
            doc = describe(rgb, pose.landmarks)
            img.crop(doc["crop"]).save(target / (key + ".png"))
            observations[key] = doc
    out = dict(
        sheet=sha(source),
        review=sha(folder / "review.json"),
        blockers=report["blocked"],
        observations=observations,
    )
    save(folder / "skin-review.json", out)
    return out


def decision(folder, out, verdict, reason):
    """Tie both negative and positive visual findings to the inspected pixels."""
    if verdict not in ("retain", "replace") or not reason.strip():
        raise ValueError("Choose a verdict and supply the visual finding")
    if verdict == "retain" and out["blockers"]:
        raise ValueError("Cannot override the automatic review")
    key = out["review"]
    path = HERE / "skin-decisions.json"
    store = read(path) if path.exists() else {}
    row = dict(
        sheet=out["sheet"],
        result=verdict,
        reason=reason,
        subject=folder.parent.parent.name,
        attempt=folder.parent.name,
        detail=out["observations"],
        blocked=out["blockers"],
    )
    if key in store and store[key] != row:
        raise ValueError("Decision already recorded for these exact inputs")
    store[key] = row
    save(path, store)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("seed", type=int)
    cli.add_argument("variant")
    cli.add_argument("--retain", metavar="REASON")
    cli.add_argument("--replace", metavar="REASON")
    args = cli.parse_args()
    folder = location(args.name, args.seed, args.variant) / "colour"
    if args.retain or args.replace:
        out = read(folder / "skin-review.json")
        if out["sheet"] != sha(plate(folder)) or out["review"] != sha(folder / "review.json"):
            raise ValueError("Source changed since inspection")
        if args.retain and args.replace:
            cli.error("Conflicting verdicts")
        decision(folder, out, "retain" if args.retain else "replace", args.retain or args.replace)
    else:
        out = inspect(folder)
    print(out["review"], out["blockers"])
    for k in ("front", "left45"):
        print(k, out["observations"][k])
