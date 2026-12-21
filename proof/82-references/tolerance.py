"""Sensitivity of projected colour support to a bounded image registration error."""

import argparse
import json
import cv2
import numpy as np
from angle_cost import windows
from bank import BANK, REVIEW, updating, read
from challenge import mesh
from depth.camera import Camera
from depth.rays import face_geometry
from footprint import observe, projected, plot
from raster import raster
from reference_views import load
from refits import record
from sculpt.store import Cache, encode
from sets import DEVELOPMENT, TEST, reviewed

# Fractions of the height in each source. The foreground and clothing masks
# already had their ordinary margin applied, including in the baseline.
LEVELS = {"base": 0, "quarter": 0.0025, "half": 0.005, "one": 0.01, "two": 0.02}


def distances(eligible, blue):
    """Integer Chebyshev distances. Stepping off the image also loses support."""
    if eligible.shape != blue.shape or (eligible & blue).any():
        raise ValueError("Invalid material masks")
    outside = np.pad(eligible.astype(np.uint8), 1)
    margin = cv2.distanceTransform(outside, cv2.DIST_C, 3)[1:-1, 1:-1]
    near_blue = cv2.distanceTransform((~blue).astype(np.uint8), cv2.DIST_C, 3)
    return margin, near_blue


def rays(surface, frames, source):
    normals, area = face_geometry(surface.xyz, surface.faces)
    centres = surface.xyz[surface.faces].mean(1)
    counts = np.zeros((len(LEVELS), len(centres)), np.uint8)
    veto = np.zeros_like(counts, bool)
    displacements = {}
    for frame, (colour, use, blue) in zip(frames, observe(source), strict=True):
        camera = Camera(**frame["camera"])
        h, w = frame["shape"]
        grid = np.array(colour.shape[:2][::-1])
        xyz = camera.project(surface.xyz)
        factor = grid / [w, h]
        xyz[:, :2] = (xyz[:, :2] + 0.5) * factor - 0.5
        z = raster(xyz, surface.faces, *map(int, grid))[2]
        # Hold the view direction and occlusion test fixed. Vary only the
        # correspondence between an already visible point and the colour grid.
        visible, _, _ = projected(
            centres, normals, camera, (h, w), grid, z, np.ones_like(use), blue, colour
        )
        ids = np.flatnonzero(visible > 0)
        q = (camera.project(centres[ids])[:, :2] + 0.5) * factor - 0.5
        x, y = np.rint(q).astype(int).T
        a, b = distances(use, blue)
        safe = a[y, x]
        cover = b[y, x]
        height = source["frames"][frame["name"]]["box"][3]
        radii = {label: round(height * m) for label, m in LEVELS.items()}
        displacements[frame["name"]] = radii
        for i, r in enumerate(radii.values()):
            counts[i, ids] += safe > r
            veto[i, ids] |= cover <= r
    if np.any(counts[1:] > counts[:-1]) or np.any(veto[:-1] & ~veto[1:]):
        raise AssertionError("Inconsistent support bounds")
    return (
        centres,
        area,
        np.where(veto, np.where(counts > 0, 3, 4), np.minimum(counts, 2)),
        displacements,
    )


def statistics(cls, area):
    w = np.bincount(cls, weights=area, minlength=5)
    if not w.sum():
        raise ValueError("Empty region")
    missing, one, repeated, conflict, blue = w / w.sum()
    return {
        k: round(float(v), 5)
        for k, v in dict(
            supported=one + repeated,
            repeated=repeated,
            conflict=conflict,
            blueOnly=blue,
            none=missing,
        ).items()
    }


def study(name):
    stamp = reviewed()[name]["report"]
    report = load(stamp)
    original = read(REVIEW / "catalog.json")[name]["survey-approved"]["key"]
    base = load(original)
    survey = base["survey"]
    if survey["report"] != stamp or report["name"] != name:
        raise ValueError("Wrong baseline")
    source = load(survey["inputs"]["colour"])
    frames = record(survey["inputs"]["cameraFit"])["frames"]
    surface = mesh(record(survey["inputs"]["relaxed"]))
    c, w, classes, displacements = rays(surface, frames, source)
    areas = windows(c, report["height"])
    result = {}
    labels = {}
    for key, cls in zip(LEVELS, classes, strict=True):
        result[key] = {
            region: statistics(cls, w * mask) for region, mask in areas.items()
        }
        labels[key] = cls.copy()
        labels[key][~areas["body"]] = 5
    check = survey["probes"]["relaxed"]
    for k, values in result["base"].items():
        saved = check["eight"] if k == "body" else check["bands"][k]
        if any(abs(saved[t] - v) > 0.000011 for t, v in values.items()):
            raise ValueError(f"{name} {k} baseline changed")
    output = plot(surface, frames, labels)
    for k, f in output.items():
        old = base["frames"][k]
        f["thumb"] = old["thumb"]
        if f["images"]["base"] != old["images"]["eight"]:
            raise ValueError("Original projection changed")
    data = dict(
        source=original,
        report=stamp,
        levels=LEVELS,
        radii=displacements,
        regions=result,
    )
    row = dict(
        name=name,
        role="colour-tolerance",
        kind="body",
        views=base["views"],
        frames=output,
        inputs=base["inputs"],
        tolerance=data,
    )
    code = Cache(BANK, False).blob(encode(row), "json").split(".")[0]
    with updating(REVIEW / "catalog.json") as index:
        if index[name]["survey-approved"]["key"] != original:
            raise ValueError("Changed original")
        index[name][row["role"]] = dict(
            key=code,
            title="Colour registration tolerance",
            kind="body",
            report=stamp,
            views=row["views"],
        )
    return dict(key=code, **data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="+", choices=DEVELOPMENT + TEST)
    print(
        json.dumps(
            {n: study(n) for n in cli.parse_args().names}, indent=2, allow_nan=False
        )
    )
