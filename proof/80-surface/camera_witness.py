"""Evaluate the camera hypothesis against untouched registered source frames."""

import os
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from assessment import name, read, CACHE_ROOT
from outline_fit import outline_fit
from outline_probe import evaluate, observations
from depth.shell.calibrate import Plate, paired_report


def report(person, seed, tag, out, opts):
    folder = CACHE_ROOT / "sheets" / name(person) / f"{seed}-clean"
    os.environ["THRUM_MERGE_CACHE"] = str(folder)
    os.environ["THRUM_MERGE_REPORT"] = str(folder / "verified")
    from run_pair import inputs, CACHE
    from shape_check import plates

    if CACHE != folder:
        raise ValueError("Mixed caches")
    cv2.setNumThreads(1)
    first, span = observations(person, seed, tag)
    meta = read(folder / tag / "sculpt/complete.json")
    s = inputs(person)
    truth = plates(s, meta["calibration"])
    keys = [a.key for a in first]
    grid = {e.name: e for e in truth}
    if set(keys) != set(grid.keys()) or not all(
        a.camera.record() == grid[a.key].camera.record() for a in first
    ):
        raise ValueError("Mixed poses")
    paired = [Plate(grid[k], span, 0.017 * span, 3, True) for k in keys]
    if opts.get("cross", False):
        from cross_view import solve

        changed, result = solve(
            first,
            span,
            [grid[k] for k in keys],
            debug=True,
            **{k: v for k, v in opts.items() if k != "cross"},
        )
    else:
        changed, result = outline_fit(first, span, debug=True, **opts)
    result["source"] = dict(
        case=person,
        seed=seed,
        tag=tag,
        calibration=meta["calibration"],
        maps={a.key: a.source for a in first},
    )
    result["parameters"] = opts
    result["paired"] = paired_report(paired, [a.camera for a in changed])
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for mode, group in [("before", first), ("adjusted", changed)]:
        for record in evaluate(group, span, step=4):
            records.append(dict(calibration=mode, **record))
    if first[0].camera.record() != changed[0].camera.record():
        raise ValueError("Moved front")
    out.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    with out.with_suffix(".csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    for i, k in enumerate(keys):
        b, a = records[i], records[len(keys) + i]
        p = result["paired"][k]
        values = [
            p["adjusted"][m][j] - p["previous"][m][j]
            for m in ["depth", "normal"]
            for j in [0, 1]
        ]
        print(
            k,
            b["emptyConvex"],
            a["emptyConvex"],
            round(b["meanMm"], 2),
            round(a["meanMm"], 2),
            *np.round(values, 2),
            p["gained"] - p["lost"],
        )
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("case", type=name)
    cli.add_argument("tag", type=name)
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--options", type=json.loads, default={})
    cli.add_argument("--out", type=Path, required=True)
    parsed = cli.parse_args()
    report(parsed.case, parsed.seed, parsed.tag, parsed.out, parsed.options)
