"""Compare posed silhouette transfer at fixed distance in the small camera trials."""

import numpy as np
from PIL import Image
from krea_camera import project, CAMERAS
from krea_consistency import silhouette, overlap, hull
from krea_seed_guide import filename
from krea_seed_review import get
from krea_switch import INPUT

PROBES = {"upper": 4.10, "waist": 2.40, "hip": 0.0}


def bands(mask):
    if mask.dtype != np.bool_ or mask.shape != (1152, 768):
        raise ValueError("Body masks only")
    c = project("front", False)[0]
    result = {}
    for k, y in PROBES.items():
        x, b, _ = np.rint(c.project(np.array([0, y, 0.1])) * 768 / 5632).astype(int)
        widths = []
        for row in mask[b - 4 : b + 5]:
            if not row[x] or row[0] or row[-1]:
                raise ValueError("Check body registration")
            left = np.flatnonzero(~row[:x])[-1] + 1
            right = x + np.flatnonzero(~row[x:])[0]
            widths.append(right - left)
        result[k] = dict(row=int(b), width=float(np.median(widths)))
    return result


def view_mask(build, v):
    with Image.open(INPUT / filename(v, False, build, "guide")) as im:
        return np.any(np.array(im) > 0, axis=2)


def measured(n, threshold=14):
    with Image.open(get(n)) as pic:
        return silhouette(pic.convert("RGB"), threshold)


def compare(guide, taken):
    # No per-frame scale, rotation, landmark registration or silhouette repair.
    measures = {}
    for k in ("fit", "slim"):
        other = "fit" if k == "slim" else "slim"
        overlaps = {
            v: [overlap(a, guide[k][v]), overlap(a, guide[other][v])]
            for v, a in taken[k].items()
        }
        measures[k] = dict(
            ownFirst=overlaps,
            closer=sum(p > q for p, q in overlaps.values()),
            meanOwn=round(float(np.mean([p for p, q in overlaps.values()])), 5),
            meanOther=round(float(np.mean([q for p, q in overlaps.values()])), 5),
            widths=bands(taken[k]["front"]),
            guideWidths=bands(guide[k]["front"]),
        )
    measures["gap"] = {}
    for k in PROBES:
        est, ref = [
            measures["fit"][p][k]["width"] - measures["slim"][p][k]["width"]
            for p in ("widths", "guideWidths")
        ]
        measures["gap"][k] = dict(observed=est, intended=ref)
    return measures


def coverage(guide, shots):
    return {
        k: hull(group)[0]
        for k, group in {**{"guide" + k: v for k, v in guide.items()}, **shots}.items()
    }


def evidence():
    expected = {k: {v: view_mask(k, v) for v in CAMERAS} for k in ("fit", "slim")}
    trial = {}
    for run in ("one", "two"):
        for t in (9, 14, 20):
            photos = {
                k: {v: measured(run + side + "body" + v, t) for v in CAMERAS}
                for k, side in (("fit", "a"), ("slim", "b"))
            }
            e = compare(expected, photos)
            if t == 14 and run == "one":
                e["hull"] = coverage(expected, photos)
            trial[run + str(t)] = e
    return trial


if __name__ == "__main__":
    for kind in ("fit", "slim"):
        print(kind, bands(view_mask(kind, "front")))
