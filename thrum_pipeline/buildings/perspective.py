"""Fit an upright street camera to envelope corners only. Withhold the openings."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..receipts import atomic_write_json, sha256_file
from .section import Assembly, outline


def project(points, params):
    angle, distance, focal, px, py, eye = params
    x, y, z = np.asarray(points).T
    u = np.cos(angle) * x + np.sin(angle) * y
    depth = distance - np.sin(angle) * x + np.cos(angle) * y
    return np.column_stack([px + focal * u / depth, py - focal * (z - eye) / depth])


def solve(design, measurements):
    s = Assembly(design)
    a, b, e = s.a, s.b, s.e
    world = [
        (-a, -b, 0),
        (a, -b, 0),
        (a, b, 0),
        (-a, -b, e),
        (a, -b, e),
        (a, b, e),
        (0, -b - 0.3, e + s.rise + 0.25),
    ]
    # Work in units of one image width. Parallel verticals, no pitch/roll.
    observed = np.asarray(measurements["corners"]) / measurements["width"]
    extent = np.hypot(a, b)
    fit = least_squares(
        lambda p: (project(world, p) - observed).ravel(),
        x0=[0.65, 5 * extent, 2, 0.5, 0.5, 1.5],
        bounds=(
            [0.04, 1.1 * extent, 0.3, 0.3, 0.1, -1],
            [1.5, 50 * extent, 25, 0.7, 0.8, 6],
        ),
    )
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x, np.linalg.norm(project(world, fit.x) - observed, axis=1)


def inspect(directory, concept, anchors):
    spec = json.loads((directory / "building.json").read_text())["design"]
    marks = json.loads(anchors.read_text())
    params, fit_errors = solve(spec, marks)
    s = Assembly(spec)
    image = cv2.imread(str(concept))
    width = image.shape[1]
    observed = np.asarray(marks["centers"]) / marks["width"]
    predicted = []
    for side in ("front", "right"):
        s.side = side
        for o in s.spec["walls"][side]:
            loop = [s.world(x, 0, z) for x, z in outline(o)]
            pts = np.rint(project(loop, params) * width).astype(np.int32)
            cv2.polylines(image, [pts], True, (204, 246, 57), 3, cv2.LINE_AA)
            predicted.append(s.world(o["center"], 0, o["sill"] + o["height"] / 2))
    if len(predicted) != len(observed):
        raise ValueError(
            "Concept and measured elevations have different opening counts"
        )
    actual = project(predicted, params)
    errors = np.linalg.norm(actual - observed, axis=1)
    for p, q in zip(observed, actual):
        i, j = [tuple(np.rint(v * width).astype(int)) for v in (p, q)]
        cv2.line(image, i, j, (40, 110, 255), 5, cv2.LINE_AA)
        cv2.circle(image, i, 8, (40, 110, 255), -1, cv2.LINE_AA)
        cv2.circle(image, j, 7, (204, 246, 57), -1, cv2.LINE_AA)
    cv2.imwrite(str(directory / "perspective.png"), image)
    report = dict(
        concept_sha256=sha256_file(concept),
        anchors_sha256=sha256_file(anchors),
        camera=params.tolist(),
        corner_error_fraction=fit_errors.tolist(),
        held_centers_fraction=errors.tolist(),
        median=float(np.median(errors)),
        worst=float(np.max(errors)),
    )
    atomic_write_json(directory / "perspective.json", report)
    print(report["median"], report["worst"], "mean corner error", fit_errors.mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "concept", "anchors"):
        p.add_argument(name, type=Path)
    inspect(**vars(p.parse_args()))
