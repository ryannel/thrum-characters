"""Experimental second pass. Keep the front fixed and test side-bay registration.

Rectify the visible side onto a plane halfway into the reveal, then match the
opening profiles jointly. The hand-marked centres are used only for evaluation.
Write a proposal to a separate file so the primary survey stays reproducible.
"""

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from ..receipts import atomic_write_json, sha256_file
from .design import validate
from .perspective import project, solve
from .section import Assembly, outline

DENSITY = 100
REVEAL = 0.085


def wall_image(s, params, image):
    s.side = "right"
    h, w = round(s.e * DENSITY), round(2 * s.b * DENSITY)
    corners = [
        s.world(x, REVEAL, z) for x, z in [(-s.b, s.e), (s.b, s.e), (s.b, 0), (-s.b, 0)]
    ]
    src = np.float32(project(corners, params) * image.shape[1])
    dst = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(src, dst), (w, h))


def match(s, wall):
    b, g, r = cv2.split(wall.astype(np.float32))
    # Prefer dark low-chroma glazing against a warmer and brighter surround.
    response = np.clip((128 - (r + g + b) / 3) / 63, 0, 1) * np.clip(
        (58 - (r - b)) / 48, 0, 1
    )
    margin = round(0.6 * DENSITY)
    pattern = np.zeros_like(response)
    for o in s.spec["walls"]["right"]:
        if o["kind"] != "window":
            raise ValueError("This experiment expects side windows only")
        poly = np.array(
            [((x + s.b) * DENSITY, (s.e - z) * DENSITY) for x, z in outline(o)]
        )
        cv2.fillPoly(pattern, [np.rint(poly).astype(np.int32)], 1.0)
    if not pattern.any():
        raise ValueError("No visible panes")
    # Keep a fixed support for all candidate offsets, including at the edges.
    scores = cv2.matchTemplate(np.pad(response, margin), pattern, cv2.TM_CCORR_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    shift = np.array([x - margin, margin - y]) / DENSITY
    return shift, float(scores[margin, margin]), best


def refine(directory, concept, anchors):
    spec = json.loads((directory / "building.json").read_text())["design"]
    marks = json.loads(anchors.read_text())
    params, _ = solve(spec, marks)
    s = Assembly(spec)
    image = cv2.imread(str(concept))
    rectified = wall_image(s, params, image)
    delta, initial, score = match(s, rectified)
    unconstrained = delta.copy()
    if not s.timber:
        # Keep the entire arch outside the downpipe bracket, even if the image
        # would give a better match inside the pipe. Leave 10 mm working space.
        limit = s.b - (0.585 + 0.085 + 0.24 + 0.01)
        windows = s.spec["walls"]["right"]
        lo = max(-limit + a["width"] / 2 - a["center"] for a in windows)
        hi = min(limit - a["width"] / 2 - a["center"] for a in windows)
        if lo > hi:
            raise ValueError("No row translation clears the rainwater pipes")
        delta[0] = np.clip(
            delta[0], np.ceil(lo * DENSITY) / DENSITY, np.floor(hi * DENSITY) / DENSITY
        )
    proposal = copy.deepcopy(spec)
    for o in proposal["walls"]["right"]:
        o["center"] = round(o["center"] + float(delta[0]), 3)
        o["sill"] = round(o["sill"] + float(delta[1]), 3)

    def errors(d):
        starts = len(d["walls"]["front"])
        measured = np.asarray(marks["centers"])[starts:] / marks["width"]
        centers = [
            s.world(o["center"], REVEAL, o["sill"] + 0.5 * o["height"])
            for o in d["walls"]["right"]
        ]
        return np.linalg.norm(project(centers, params) - measured, axis=1).tolist()

    report = dict(
        shift_m=delta.tolist(),
        unconstrained_shift_m=unconstrained.tolist(),
        score_before=initial,
        unconstrained_score=score,
        concept_sha256=sha256_file(concept),
        before=errors(spec),
        after=errors(proposal),
    )
    try:
        validate(proposal)
    except ValueError as exc:
        report["rejected"] = str(exc)
    if np.max(abs(unconstrained)) >= 0.6 or score < 0.5:
        report["rejected"] = "Weak match or search boundary"
    if "rejected" not in report:
        atomic_write_json(directory / "proposed-design.json", proposal)
    overlays = [(spec, (70, 140, 251))]
    if "rejected" not in report:
        overlays.append((proposal, (212, 243, 64)))
    for d, color in overlays:
        for o in Assembly(d).spec["walls"]["right"]:
            pts = np.array(
                [((x + s.b) * DENSITY, (s.e - z) * DENSITY) for x, z in outline(o)]
            )
            cv2.polylines(
                rectified, [np.rint(pts).astype(np.int32)], True, color, 2, cv2.LINE_AA
            )
    cv2.imwrite(str(directory / "bays.png"), rectified)
    atomic_write_json(directory / "bays.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "concept", "anchors"):
        p.add_argument(name, type=Path)
    refine(**vars(p.parse_args()))
