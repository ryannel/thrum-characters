"""Optional regularisation for a repeated terrace. Preserve raw evidence and residuals."""

from copy import deepcopy
from pathlib import Path
import argparse
import json
import numpy as np
from ...receipts import atomic_write_json, sha256_file


def consistent(measured):
    design = deepcopy(measured)
    all_lots = design["lots"]
    edits = []

    def samples(i):
        return [
            light[1]
            for lot in measured["lots"]
            for row in lot["floors"][i : i + 1]
            for light in row
        ]

    bands = [
        float(np.median(samples(i)))
        for i in range(max(len(lot["floors"]) for lot in all_lots))
    ]
    for lot in all_lots:
        rows = lot["floors"]
        if len(rows) not in (2, 3) or len({len(row) for row in rows}) != 1:
            raise ValueError(
                f"{lot['id']} needs review. Expected a repeated window grid over two or three residential floors"
            )
        raw = np.array(rows)
        if np.any(np.ptp(raw[:, :, 0], axis=0) > 0.79):
            raise ValueError(f"{lot['id']} has conflicting columns")
        # A partial reflection can leave only half a frame. Weight consistent wide detections.
        weight = np.minimum(1, raw[:, :, 2] ** 2)
        centers = (raw[:, :, 0] * weight).sum(0) / weight.sum(0)
        widths = np.clip(np.median(raw[:, :, 2], axis=0), 0.78, 1.24)
        sills = []
        for i, row in enumerate(rows):
            target = float(np.median(raw[i, :, 1]))
            sill = 0.66 * bands[i] + 0.34 * target
            sills.append(max(4.72 if i == 0 else sills[-1] + 2.72, sill))
        for i, row in enumerate(rows):
            head = sills[i + 1] - 1.22 if i + 1 < len(rows) else sills[i] + 2.05
            height = max(1.11, min(head - sills[i], float(np.median(raw[i, :, 3]))))
            for j, box in enumerate(row):
                revised = [
                    round(float(v), 3)
                    for v in (centers[j], sills[i], widths[j], height)
                ]
                delta = max(abs(a - b) for a, b in zip(revised, box))
                edits.append(
                    dict(
                        lot=lot["id"],
                        floor=i + 1,
                        column=j + 1,
                        source=box,
                        fitted=revised,
                        max_delta_m=round(delta, 4),
                        review=delta > 0.3,
                    )
                )
                row[j] = revised
    return design, edits


def fit(source, out):
    design, edits = consistent(json.loads(source.read_text()))
    design["measured_sha256"] = sha256_file(source)
    atomic_write_json(out / "proposed.json", design)
    worst = max(r["max_delta_m"] for r in edits)
    report = dict(
        changes=edits, largest_m=worst, review=sum(r["review"] for r in edits)
    )
    atomic_write_json(out / "residuals.json", report)
    print(
        f"{len(edits)} fitted frames, {report['review']} changes over 30 cm, maximum {worst:.2f} m"
    )
    return design


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    fit(**vars(p.parse_args()))
