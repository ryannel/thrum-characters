"""Replay a pair of views and compare adaptive retakes, with and without a roof check."""

import argparse
from pathlib import Path
import json
from time import perf_counter
import cv2
from ..observe import register, observations
from ..eaves import filtered
from ..bays import infer, mark
from .coverage import score
from ....receipts import atomic_write_json, sha256_file


def retake(calibration, layout, folder):
    summary = {}
    cfg = json.loads(calibration.read_text())
    for n in range(2, len(cfg["views"]) + 1):
        ids = list(range(n))
        out = folder / str(n)
        out.mkdir(exist_ok=True, parents=True)
        start = perf_counter()
        pixels, count, frames = register(cfg, calibration.parent, ids)
        raw = observations(cfg, pixels, count)
        filtered_obs, eaves = filtered(cfg, pixels, count, raw)
        final = infer(cfg, count, filtered_obs)
        elapsed = round(perf_counter() - start, 4)
        control = infer(cfg, count, raw)
        final.update(
            eaves=eaves,
            calibration_sha256=sha256_file(calibration),
            views=[f["source"] for f in frames],
        )
        atomic_write_json(out / "proposal.json", final)
        cv2.imwrite(str(out / "rectified.png"), pixels)
        cv2.imwrite(str(out / "survey.png"), mark(pixels, cfg, final))
        # Compare observed centres before fitting as well as fitted and inferred rectangles.
        reference = json.loads(layout.read_text())

        def stats(pred):
            return {
                k: score(pred, reference, k) for k in ("agree", "evidence", "draft")
            }

        row = dict(
            views=ids,
            seconds=elapsed,
            coverage=round(float((count > 0).mean()), 4),
            review=sum(r["state"] == "review" for r in final["openings"]),
            inferred=sum(r["state"] == "inferred" for r in final["openings"]),
            comparisons=stats(final),
            control=stats(control),
            issues=final["issues"],
        )
        summary[str(n)] = row
        print(
            n,
            row["coverage"],
            row["inferred"],
            row["review"],
            [
                (v["matched"], v["proposals"], v["targets"], v["complete"])
                for v in row["comparisons"].values()
            ],
            row["issues"],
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("layout", type=Path)
    p.add_argument("folder", type=Path)
    retake(**vars(p.parse_args()))
