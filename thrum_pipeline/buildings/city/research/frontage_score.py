"""Score a saved draft in the unrectified photo using independent, approximate labels.

Labels are (centre x, centre y, width, height) grouped by lot in markup pixels.
No image or label appears in the fitted geometry. IoU is between axis-aligned
envelopes of the projected corners, not a survey of metric or 3D accuracy.
"""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ..addresses import read
from ..credits import fields
from ..harbour.scan import evidence
from ....receipts import atomic_write_json, sha256_file


def pairwise(a, b):
    """Intersection over union for two arrays of rectangles in xyxy order."""
    lower = np.maximum(a[:, None, :2], b[None, :, :2])
    upper = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.prod((upper - lower).clip(min=0), axis=-1)
    areas_a = np.prod(a[:, 2:] - a[:, :2], axis=-1)
    areas_b = np.prod(b[:, 2:] - b[:, :2], axis=-1)
    return intersection / (areas_a[:, None] + areas_b[None, :] - intersection)


def assign(labels, predicted):
    if any(
        t.ndim != 2
        or t.shape[1] != 4
        or not np.isfinite(t).all()
        or np.any(t[:, 2:] <= t[:, :2])
        for t in (labels, predicted)
    ):
        raise ValueError("Check rectangle dimensions")
    matrix = pairwise(labels, predicted)
    assignments = {}
    used = set()
    for iou, i, j in sorted(
        (
            (float(matrix[i, j]), int(i), int(j))
            for i, j in zip(*np.where(matrix >= 0.5))
        ),
        reverse=True,
    ):
        if i not in assignments and j not in used:
            assignments[i] = dict(prediction=j, iou=round(iou, 4))
            used.add(j)
    return assignments


def projected(layout, plate, ratio, inverse=None):
    out = []
    for item in layout["openings"]:
        idx = int(item["lot"][1:]) - 1
        x, b, w, h = item["box"]
        x += layout["cuts"][idx]
        corners = np.float64(
            [
                [x + a * w, b + t * h]
                for a, t in ((-0.5, 0), (0.5, 0), (0.5, 1), (-0.5, 1))
            ]
        )
        raw = np.stack(plate.project(*corners.T), axis=1)
        if inverse is not None:
            raw = cv2.perspectiveTransform(raw[None], inverse)[0]
        out.append(np.r_[raw.min(0), raw.max(0)] * ratio)
    return np.asarray(out).reshape(-1, 4)


def score(scan, proposal, labels, photo, out):
    record, plate, _, _ = evidence(scan)
    layout = read(proposal)
    if (
        sha256_file(photo) != record["digest"]
        or record["key"] != layout.get("scan")
        or layout.get("source_sha256") != record["digest"]
    ):
        raise ValueError("Mismatched photo, layout or scan")
    inverse = None
    if "datum.json" in record["files"]:
        inverse = np.float64(read(scan / "datum.json")["inverse"])
    image = cv2.imread(str(photo))
    markup = record["controls"].get("markup_width", image.shape[1])
    ratio = markup / image.shape[1]
    result = projected(layout, plate, ratio, inverse)
    targets = read(labels)
    points = np.float64([box for lot in targets["fronts"] for box in lot])
    if not len(points) or points.shape[1:] != (4,):
        raise ValueError("Supply box labels in the original image frame")
    ref = np.c_[
        points[:, :2] - points[:, 2:] * 0.5, points[:, :2] + points[:, 2:] * 0.5
    ]
    hits = assign(ref, result)
    ok = {r["prediction"] for r in hits.values()}
    omitted = set(targets.get("obscured", []))
    if not omitted <= set(range(len(ref))):
        raise ValueError("Unrecognised obscured opening")
    detail = []
    i = 0
    for lot in targets["fronts"]:
        detail.append([sum(k in hits for k in range(i, i + len(lot))), len(lot)])
        i += len(lot)
    states = [p["state"] for p in layout["openings"]]
    report = dict(
        scan=record["key"],
        layout_sha256=sha256_file(proposal),
        labels_sha256=sha256_file(labels),
        threshold=0.5,
        rule=targets.get("rule"),
        # A shop adaptation is only written after all source holds are clear
        # and its own layout has passed the shop and furnishing checks.
        passed_for_build=layout.get("issues") == []
        or (bool(layout.get("parent_layout_sha256")) and not layout.get("issues")),
        matched=len(hits),
        predicted=len(result),
        labels=len(ref),
        per_group=detail,
        less_obscured=[len(set(hits) - omitted), len(points) - len(omitted)],
        matches_by_state=Counter(states[i] for i in ok),
        proposals_by_state=Counter(states),
        pairs=hits,
        **fields(layout),
    )
    out.mkdir(exist_ok=True, parents=True)
    view = cv2.resize(
        image, (markup, round(image.shape[0] * ratio)), interpolation=cv2.INTER_AREA
    )
    for k, data in enumerate((ref, result)):
        for i, box in enumerate(data):
            if k and i in ok:
                continue
            colour = (
                (248, 128, 255)
                if k
                else (147, 249, 85)
                if i in hits
                else (28, 128, 253)
            )
            pts = np.rint(box).astype(int).reshape(2, 2)
            cv2.rectangle(view, *pts, colour, 2, cv2.LINE_AA)
    window = np.r_[ref, result]
    a, b = np.floor(window.min(0)[:2] - 37).clip(min=0).astype(int)
    c, d = np.ceil(window.max(0)[2:] + 37).astype(int)
    if not cv2.imwrite(str(out / "comparison.png"), view[b:d, a:c]):
        raise OSError("Unable to write the comparison")
    atomic_write_json(out / "measure.json", report)
    return {
        k: v
        for k, v in report.items()
        if k
        in (
            "matched",
            "predicted",
            "labels",
            "per_group",
            "less_obscured",
            "matches_by_state",
            "passed_for_build",
        )
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("scan", "proposal", "labels", "photo", "out"):
        cli.add_argument(name, type=Path)
    print(score(**vars(cli.parse_args())))
