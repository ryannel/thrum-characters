"""Score calibrated partial captures separately from fitted or invented windows."""

from pathlib import Path
from statistics import median
import argparse
import json
import numpy as np
from ..observe import inspect
from .cmp import matches
from ....receipts import atomic_write_json, sha256_file

CASES = {
    "center": [1],
    "pair": [2, 3],
    "three": [1, 2, 3],
    "five": [1, 2, 3, 4, 5],
    "seven": [1, 2, 3, 4, 5, 6, 7],
    "unmasked": [1, 2, 3, 4, 5, 6, 7],
}


def bbox(box):
    x, z, w, h = box
    return (x - w / 2, z, x + w / 2, z + h)


def score(proposal, layout, mode):
    correct = 0
    predictions = 0
    targets = 0
    complete = 0
    error = []
    dimensions = []
    for lot in layout["lots"]:
        truth = np.float32(
            [bbox(item) for floor in lot["floors"] for item in floor]
        ).reshape(-1, 4)
        use = [
            r
            for r in proposal["openings"]
            if r["lot"] == lot["id"]
            and (
                mode == "draft"
                or (
                    r["state"] != "inferred"
                    and (mode == "evidence" or r["state"] == "observed")
                )
            )
        ]
        pred = np.float32(
            [
                [*bbox(row["fit" if mode == "draft" else "source"]), row["known"]]
                for row in use
            ]
        ).reshape(-1, 5)
        matched = matches(pred, truth)
        correct += len(matched)
        targets += len(truth)
        predictions += len(pred)
        complete += int(len(matched) == len(truth) == len(pred))
        for i, j, _ in matched:
            a, b = pred[i, :4], truth[j]
            error.append(float(np.linalg.norm((a[:2] + a[2:] - b[:2] - b[2:]) * 0.5)))
            dimensions.append(float(np.abs((a[2:] - a[:2]) - (b[2:] - b[:2])).max()))
    return dict(
        matched=correct,
        proposals=predictions,
        targets=targets,
        complete=complete,
        p50_center_m=round(median(error), 4) if error else None,
        p95_center_m=round(float(np.percentile(error, 95)), 4) if error else None,
        p50_size_m=round(median(dimensions), 4) if dimensions else None,
        precision=round(correct / max(predictions, 1), 4),
        recall=round(correct / max(targets, 1), 4),
    )


def evaluate(calibration, layout, folder):
    summary = {}
    for name, ids in CASES.items():
        out = folder / name
        raw = inspect(
            calibration, out, [j - 1 for j in ids], mask=name != "unmasked", roof=False
        )
        # No access to window locations before vision and inference have completed.
        reference = json.loads(layout.read_text())
        result = json.loads((out / "proposal.json").read_text())
        report = dict(
            views=ids,
            seconds=raw["seconds"],
            coverage=round(raw["coverage"], 4),
            repeated=round(raw["repeated"], 4),
            inferred=sum(r["state"] == "inferred" for r in result["openings"]),
            review=sum(r["state"] == "review" for r in result["openings"]),
            issues=result["issues"],
            comparisons={
                k: score(result, reference, k) for k in ("agree", "evidence", "draft")
            },
        )
        summary[name] = report
        print(
            name,
            report["coverage"],
            [
                (k, v["matched"], v["proposals"], v["targets"], v["complete"])
                for k, v in report["comparisons"].items()
            ],
            report["issues"],
            flush=True,
        )
        atomic_write_json(
            folder / "scores.json",
            dict(
                input=sha256_file(calibration),
                layout=sha256_file(layout),
                results=summary,
            ),
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("layout", type=Path)
    p.add_argument("folder", type=Path)
    evaluate(**vars(p.parse_args()))
