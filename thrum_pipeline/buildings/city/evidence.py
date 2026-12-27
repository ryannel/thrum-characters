"""Combine independent measurements of the same plane. Keep unsupported rows visible."""

from copy import deepcopy
from pathlib import Path
from statistics import median
import argparse
import json
import cv2
from ...receipts import atomic_write_json, sha256_file
from .survey import run
from .fit import fit


def center(row):
    return median(z + h * 0.5 for _, z, _, h in row)


def reconcile(glass, frames):
    for k in ("cuts", "grade", "band", "px_per_m", "source_sha256"):
        if glass[k] != frames[k]:
            raise ValueError(
                f"{k} differs. Combine only registered observations from the same image"
            )
    if len(glass["lots"]) != len(frames["lots"]):
        raise ValueError("Mismatched lot count")
    result = deepcopy(glass)
    result["detector"] = "paired"
    evidence = []
    for lot, other in zip(result["lots"], frames["lots"]):
        if (lot["id"], lot["width"]) != (other["id"], other["width"]):
            raise ValueError("Lot boundaries differ")
        rows = [(row, None) for row in lot["floors"]]
        for frame in other["floors"]:
            matches = [
                j
                for j, (row, _) in enumerate(rows)
                if row and abs(center(row) - center(frame)) < 0.8
            ]
            if not matches:
                rows.append((None, frame))
            elif len(matches) == 1 and rows[matches[0]][1] is None:
                rows[matches[0]] = (rows[matches[0]][0], frame)
            else:
                raise ValueError(f"{lot['id']} ambiguous vertical registration")
        rows.sort(key=lambda pair: center(pair[0] or pair[1]))
        verified = []
        for i, (a, b) in enumerate(rows):
            chosen = a or b
            disagreement = None
            if a and b:
                if len(a) != len(b):
                    raise ValueError(
                        f"{lot['id']} conflicting bay counts. Inspect both overlays"
                    )
                disagreement = max(
                    ((x - u) ** 2 + (z + h / 2 - v - t / 2) ** 2) ** 0.5
                    for (x, z, _, h), (u, v, _, t) in zip(a, b)
                )
                if disagreement > 0.76:
                    raise ValueError(f"{lot['id']} inconsistent window centres")
            verified.append(chosen)
            evidence.append(
                dict(
                    lot=lot["id"],
                    floor=i + 1,
                    count=len(chosen),
                    support=("both" if a and b else ("glass" if a else "frames")),
                    max_center_disagreement_m=disagreement,
                    review=(not (a and b)) or disagreement > 0.23,
                )
            )
        lot["floors"] = verified
    return result, evidence


def paired(image, out, count=6, length=42.0, calibration=None):
    observed = []
    rejected = {}
    for detector in ("glass", "frames"):
        try:
            observed.append(
                run(image, out / detector, count, length, calibration, detector)
            )
        except ValueError as exc:
            rejected[detector] = str(exc)
    if not observed:
        raise ValueError(f"No usable observations {rejected}")
    if len(observed) == 2:
        design, rows = reconcile(*observed)
    else:
        design = observed[0]
        rows = [
            dict(
                lot=lot["id"],
                floor=i + 1,
                count=len(row),
                support=design["detector"],
                review=True,
            )
            for lot in design["lots"]
            for i, row in enumerate(lot["floors"])
        ]
    overlay = cv2.imread(str(image))
    ppm = design["px_per_m"]
    for lot, cut in zip(design["lots"], design["cuts"]):
        cv2.line(overlay, (cut, 100), (cut, design["grade"]), (198, 141, 42), 3)
        for i, row in enumerate(lot["floors"]):
            evidence = next(
                r for r in rows if r["lot"] == lot["id"] and r["floor"] == i + 1
            )
            color = (42, 168, 250) if evidence["review"] else (100, 227, 75)
            for x, z, w, h in row:
                a = (
                    round(cut + ppm * (x - w / 2)),
                    round(design["grade"] - ppm * (z + h)),
                )
                b = round(cut + ppm * (x + w / 2)), round(design["grade"] - ppm * z)
                cv2.rectangle(overlay, a, b, color, 4)
    review = sum(r["count"] for r in rows if r["review"])
    total = sum(r["count"] for r in rows)
    print(total, "openings,", review, "need review")
    atomic_write_json(out / "measurements.json", design)
    atomic_write_json(
        out / "evidence.json",
        dict(
            source_sha256=sha256_file(image),
            rows=rows,
            rejected=rejected,
            detected=total,
            review=review,
        ),
    )
    cv2.imwrite(str(out / "survey.png"), overlay)
    return fit(out / "measurements.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--length", type=float, default=42.0)
    p.add_argument("--calibration", type=lambda s: json.loads(Path(s).read_text()))
    paired(**vars(p.parse_args()))
