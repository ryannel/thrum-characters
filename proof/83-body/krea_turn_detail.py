"""Cross-camera diagnostics on the saved small portrait runs, without new sampling.

Each first camera supplies head surface coordinates on the original pose fixture.
Reproject into the second camera before comparing colour and spatial variation.
No alignment to the observed spots. The proxy describes a hypothesis, not a scan.
"""

from functools import lru_cache

import cv2
import numpy as np

from krea_camera import HERE
from krea_fill import PREV, ROOT
from krea_flash_proof import rgb
from krea_review import digest, bank
from krea_seed_checks import guard
from krea_seed_guide import rig, project, native, raster, interp

RUNS = {"lockone": PREV, "redone": PREV, "fillfirst": ROOT}
PAIRS = (
    ("front", "quarter"),
    ("front", "rightquarter"),
    ("rear", "topleft"),
    ("rear", "topright"),
    ("topleft", "topright"),
    ("quarter", "profile"),
    ("rightquarter", "right"),
    ("profile", "topleft"),
    ("right", "topright"),
    ("quarter", "lowleft"),
    ("rightquarter", "lowright"),
    ("front", "lowleft"),
    ("front", "lowright"),
)


def project_at(view, world):
    cam = project(view, True)[0]
    left, top, right, _ = native(view)
    p = cam.project(world)
    p[:, :2] = (p[:, :2] - [left, top]) * 768 / (right - left)
    return p


def areas(points):
    x, y, z = points.T
    return dict(
        forehead=(y >= 7.59) & (y <= 8.04) & (abs(x) < 0.45) & (z > 0.96),
        cheek=(y >= 6.83) & (y <= 7.12) & (abs(x) > 0.31) & (abs(x) < 0.55) & (z > 0.9),
        crown=(y > 8.04) & (z < 1.10),
        back=(y >= 7.05) & (y <= 8.04) & (z < 0.44),
        temple=(y > 7.44) & (y <= 8.04) & (abs(x) > 0.45) & (z >= 0.44),
        jaw=(y > 6.35) & (y < 6.79) & (abs(x) > 0.23) & (z > 0.79),
        chin=(y > 6.20) & (y <= 6.49) & (abs(x) < 0.23) & (z > 0.88),
    )


@lru_cache(maxsize=2)
def receipts(folder):
    label = "krea-fill.json" if folder == ROOT else "krea-latent.json"
    p = folder / "all-receipts.json"
    if bank.read(HERE / label)["receipts"] != digest(p):
        raise ValueError("Check prior receipts")
    return bank.read(p)


@lru_cache(maxsize=4)
def images(v):
    mask = np.ones((960, 768), bool)
    frames = {}
    for run, folder in RUNS.items():
        name = run + v
        p = folder / (name + ".png")
        expected = receipts(folder)[name]
        graph = p.with_suffix(".json")
        if digest(p) != expected["photo"] or digest(graph) != expected["graph"]:
            raise ValueError("Check " + name)
        token = bank.read(graph)["start"]["inputs"]["image"]
        input_file = folder / "inputs" / token
        if digest(input_file) != expected["inputs"][token]:
            raise ValueError("Changed input")
        img = rgb(p)
        mask &= guard(v, img)
        frames[run] = img[:, :, 1].astype("f")
        frames[run + "Guide"] = rgb(input_file)[:, :, 1].astype("f")
    return mask, frames


@lru_cache(maxsize=4)
def rays(v):
    x, t, n = rig("fit")
    cam = project(v, True)[0]
    face, bary, depth = raster(project_at(v, x), t, 768, 960)
    region = face >= 0
    world = np.zeros((960, 768, 3), "f")
    world[region] = interp(x, t, face[region], bary[region])
    direction = interp(n, t, face[region], bary[region])
    normal = np.zeros((960, 768), "f")
    normal[region] = direction @ cam.R[-1]
    row, col = np.where(region)
    recheck = project_at(v, world[region])
    if (
        np.max(abs(recheck[:, :2] - np.column_stack([col, row]))) > 0.01
        or np.max(abs(recheck[:, 2] - depth[region])) > 1e-4
    ):
        raise ValueError("Ray convention changed")
    return world, depth, normal


def correlation(a, b, mask):
    if a.shape != b.shape or a.shape != mask.shape or mask.dtype != np.bool_:
        raise ValueError("Check correspondence")
    x = a[mask].astype("d")
    y = b[mask].astype("d")
    if len(x) < 256 or min(x.std(), y.std()) < 1.0e-5:
        return None
    return round(float(np.corrcoef(x, y)[0, 1]), 5)


def contrast(a, s):
    return cv2.GaussianBlur(a, (0, 0), s) - cv2.GaussianBlur(a, (0, 0), s * 3)


def check(first, second):
    world, _, nz = rays(first)
    _, depth, zn = rays(second)
    left, L = images(first)
    right, R = images(second)
    pts = world.reshape(-1, 3)
    coords = project_at(second, pts).reshape(world.shape).astype("f")
    xy = coords[:, :, :2].copy()

    def read(data):
        return cv2.remap(
            data, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )

    valid = (
        left
        & (nz > 0.48)
        & (read(zn) > 0.48)
        & (read(right.astype("f")) > 0.999)
        & (abs(read(depth) - coords[:, :, 2]) < 0.006)
    )
    # Keep both bands and every small shift well inside a visible patch.
    core = (
        cv2.erode(
            valid.astype("uint8"),
            np.ones((17, 17), "uint8"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    zones = {name: core & m.reshape(core.shape) for name, m in areas(pts).items()}
    keep = {k: v for k, v in zones.items() if v.sum() >= 600}
    result = {k: dict(pixels=int(v.sum()), results={}) for k, v in keep.items()}
    for key, source in L.items():
        if not keep:
            break
        other = read(R[key])
        fine = contrast(source, 0.95)
        check = contrast(other, 0.95)
        broad = contrast(source, 2.0)
        test = contrast(other, 2.0)
        for k, m in keep.items():
            row, col = np.where(m)
            left_y, left_x = row.min(), col.min()
            box = np.s_[left_y : row.max() + 1, left_x : col.max() + 1]
            # Search only a translation. Do not bend or move individual marks.
            scores = []
            for dy in range(-4, 5):
                for dx in range(-4, 5):
                    s = correlation(
                        fine[box],
                        check[
                            left_y + dy : row.max() + dy + 1,
                            left_x + dx : col.max() + dx + 1,
                        ],
                        m[box],
                    )
                    if s is not None:
                        scores.append((s, dx, dy))
            result[k]["results"][key] = dict(
                fine=correlation(fine, check, m),
                coarse=correlation(broad, test, m),
                best=list(max(scores)) if scores else None,
                rms=[round(float(t[m].std()), 4) for t in (fine, check)],
            )
    return result


def main():
    report = {}
    for a, b in PAIRS:
        result = check(a, b)
        report[a + "-" + b] = result
        print(
            a,
            b,
            {
                k: [v["pixels"]]
                + [
                    v["results"][n]["fine"]
                    for n in ("lockoneGuide", "lockone", "redone", "fillfirst")
                ]
                for k, v in result.items()
            },
            flush=True,
        )
    data = bank.encode(report)
    p = ROOT / "turn-detail.json"
    if not p.exists():
        p.write_bytes(data)
    if p.read_bytes() != data:
        raise ValueError("Check registered pairs")
    print("Verified", digest(p))


if __name__ == "__main__":
    main()
