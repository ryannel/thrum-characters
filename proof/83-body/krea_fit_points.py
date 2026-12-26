"""Cross-camera colour measurements on unmodified K1 close-ups and their 3D guides."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from krea_fit import ROOT
from krea_fit_model import camera, diagnostic_names, model
from krea_tint import read, digest, exact, encode
from krea_turn_detail import areas, correlation, contrast, PAIRS
from h3_pose_study import raster, interp


@lru_cache(maxsize=3)
def frame(view):
    n = diagnostic_names(True)[view]
    p = ROOT / (n + ".png")
    graph = p.with_suffix(".json")
    stats = read(p.with_suffix(".metrics"))
    if digest(p) != stats["photo"] or digest(graph) != stats["graph"]:
        raise ValueError(n)
    pigment = read(graph)["paint"]["inputs"]["image"]
    path = ROOT / "inputs" / pigment
    if digest(path) != stats["inputs"][pigment] or stats["view"] != view:
        raise ValueError("Check skin guide")
    q, tri, rotation, normals, w, h = camera(view, True)
    hit, bary, depth = raster(q, tri, w, h)
    mask = hit >= 0
    facing = np.zeros_like(depth)
    facing[mask] = interp(normals, tri, hit[mask], bary[mask]) @ rotation[2]
    world = np.zeros((h, w, 3), "f")
    world[mask] = interp(model()[0], tri, hit[mask], bary[mask])
    src = interp(q, tri, hit[mask], bary[mask])
    y, x = np.where(mask)
    if np.max(abs(src[:, :2] - np.column_stack([x, y]))) > 0.01:
        raise ValueError("Check raster convention")
    images = {}
    for key, file in (("guide", path), ("sample", p)):
        with Image.open(file) as im:
            if im.size != (w, h):
                raise ValueError("Unexpected framing")
            images[key] = np.asarray(im.convert("RGB"), "f")[:, :, 1]
    return q, hit, bary, depth, facing, world, images


def shifts(a, b, mask):
    """Best whole-patch translation within four pixels. Includes a zero shift."""
    y, x = np.where(mask)
    t = int(y.min())
    lft = int(x.min())
    r = int(x.max()) + 1
    end = int(y.max()) + 1
    if t < 4 or lft < 4 or r > mask.shape[1] - 4 or end > mask.shape[0] - 4:
        raise ValueError("Missing comparison margin")
    scores = []
    patch = np.s_[t:end, lft:r]
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            k = correlation(
                a[patch], b[t + dy : end + dy, lft + dx : r + dx], mask[patch]
            )
            if k is not None:
                scores.append([k, dx, dy])
    return max(scores) if scores else None


def measure(a, b):
    _, hit, weights, _, facing, world, left = frame(a)
    q, _, _, depth, slope, _, right = frame(b)
    mask = hit >= 0
    coords = np.zeros_like(world)
    # Use the same triangle and three weights as the colour shader.
    coords[mask] = interp(q, model()[1], hit[mask], weights[mask])
    xy = np.ascontiguousarray(coords[:, :, :2])

    def sample(field):
        return cv2.remap(
            field, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )

    valid = (
        mask
        & (facing > 0.48)
        & (sample(slope) > 0.48)
        & (np.abs(sample(depth) - coords[:, :, 2]) < 0.006)
    )
    core = cv2.erode(
        valid.astype("uint8"),
        np.ones((17, 17), "uint8"),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    regions = {}
    for name, area in areas(world.reshape(-1, 3)).items():
        selected = core & area.reshape(core.shape)
        if selected.sum() >= 600:
            regions[name] = selected
    report = {key: {"pixels": int(m.sum())} for key, m in regions.items()}
    for key, src in left.items():
        dest = sample(right[key])
        fine, other = contrast(src, 0.95), contrast(dest, 0.95)
        low, low_other = contrast(src, 2.0), contrast(dest, 2.0)
        for name, region in regions.items():
            report[name][key] = dict(
                fine=correlation(fine, other, region),
                best=shifts(fine, other, region),
                coarse=correlation(low, low_other, region),
            )
    return report


def run():
    report = {}
    for a, b in PAIRS:
        result = measure(a, b)
        report[a + "-" + b] = result
        print(a, b, len(result), flush=True)
    records = [r for pair in report.values() for r in pair.values()]
    if not records:
        raise ValueError("Insufficient surface")
    summary = {}
    for k in ("guide", "sample"):
        summary[k] = {}
        for m in ("fine", "coarse", "best"):
            scores = [item[k][m] for item in records if item[k][m] is not None]
            summary[k][m] = round(
                float(np.median([s[0] if m == "best" else s for s in scores])), 5
            )
    result = dict(
        pairCount=len(PAIRS), regions=len(records), medians=summary, pairs=report
    )
    exact(ROOT / "projected-marks.json", encode(result), True)
    print(len(records), summary)


if __name__ == "__main__":
    run()
