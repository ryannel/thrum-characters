"""Explicit, hashed source-space corrections. Rebuild a proposal without changing observations."""

from copy import deepcopy
from pathlib import Path
from statistics import median
import argparse
import json
import cv2
from ...receipts import atomic_write_json, sha256_file
from .fit import fit


def corrected(measured, image, marks, out):
    data = deepcopy(json.loads(measured.read_text()))
    pixels = cv2.imread(str(image))
    edits = json.loads(marks.read_text())
    if not sha256_file(image) == data["source_sha256"] == edits["source_sha256"]:
        raise ValueError("Corrections refer to another source")
    ppm = data["px_per_m"]
    k = pixels.shape[1] / edits["annotated_width"]
    for row in edits.get("remove", []):
        lot = next(lot for lot in data["lots"] if lot["id"] == row["lot"])
        del lot["floors"][row["floor"] - 1][row["column"] - 1]
    for x1, y1, x2, y2 in edits.get("add", []):
        left, top, right, bottom = [int(round(x * k)) for x in (x1, y1, x2, y2)]
        if not (
            0 <= left < right < pixels.shape[1] and 0 <= top < bottom < data["grade"]
        ):
            raise ValueError("Invalid source-space box")
        i = next(
            (
                i
                for i, (a, b) in enumerate(zip(data["cuts"], data["cuts"][1:]))
                if a < left and b > right
            ),
            None,
        )
        if i is None:
            raise ValueError("Manual correction crosses a lot boundary")
        x = ((left + right) * 0.5 - data["cuts"][i]) / ppm
        z = (data["grade"] - bottom) / ppm
        w, h = (right - left) / ppm, (bottom - top) / ppm
        target = data["lots"][i]["floors"]
        match = next(
            (
                row
                for row in target
                if row
                and abs(median(v + t / 2 for _, v, _, t in row) - z - h / 2) < 0.84
            ),
            None,
        )
        if match is None:
            match = []
            target.append(match)
        match.append([round(u, 3) for u in (x, z, w, h)])
        match.sort()
        cv2.rectangle(pixels, (left, top), (right, bottom), (91, 117, 249), 5)
    for lot, cut in zip(data["lots"], data["cuts"]):
        lot["floors"] = [row for row in lot["floors"] if row]
        lot["floors"].sort(key=lambda row: median(v + t * 0.5 for _, v, _, t in row))
        for row in lot["floors"]:
            for x, z, w, h in row:
                a = (
                    round(cut + ppm * (x - w / 2)),
                    round(data["grade"] - ppm * (z + h)),
                )
                b = (round(cut + ppm * (x + w / 2)), round(data["grade"] - ppm * z))
                cv2.rectangle(pixels, a, b, (104, 220, 70), 2)
    data["raw_sha256"] = sha256_file(measured)
    data["annotations_sha256"] = sha256_file(marks)
    atomic_write_json(out / "amended.json", data)
    cv2.imwrite(str(out / "amended.png"), pixels)
    return fit(out / "amended.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("measured", "image", "marks", "out"):
        p.add_argument(name, type=Path)
    corrected(**vars(p.parse_args()))
