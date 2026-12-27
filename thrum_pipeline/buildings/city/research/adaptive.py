"""Generate new camera trials and compare uniform and targeted views at equal shot counts."""

from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import statistics
from ..scout import scout
from ..recipe import save
from .retake import retake
from ....receipts import atomic_write_json, sha256_file


def trial(out, seed, cache, width=1664, samples=3):
    root = out / str(seed)
    folder = root / "layout"
    if not (folder / "layout.json").exists():
        save(folder, seed=seed)

    def run(name, module, *args):
        with (root / (name + ".log")).open("w") as stream:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "thrum_pipeline.buildings.city" + module,
                    *map(str, args),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                env={**os.environ, "THRUM_OFFLINE": "1"},
            )

    run(
        "compile",
        "",
        folder / "layout.json",
        folder / "style.json",
        folder,
        "--cache",
        cache,
    )
    opts = ["--varied", "--seed", seed, "--width", width, "--samples", samples]
    run("fixed", ".research.cameras", folder, root / "base", *opts)
    base = root / "base/calibration.json"
    fixed = json.loads(base.read_text())
    # Equal starting pair and identical shot budgets. The extra fixed shots
    # are not inputs to the planner. Its only inputs are masks and controls.
    fixed["views"] = [fixed["views"][i] for i in [1, 2, 0, 3, 4]]
    ordered = root / "base/ordered.json"
    atomic_write_json(ordered, fixed)
    plan = root / "scout.json"
    scout(ordered, plan, [0, 1], budget=3)
    run(
        "targeted",
        ".research.cameras",
        folder,
        root / "selected",
        *opts,
        "--base",
        ordered,
        "--plan",
        plan,
    )
    retake(ordered, folder / "layout.json", root / "fixed")
    retake(
        root / "selected/calibration.json", folder / "layout.json", root / "targeted"
    )


def aggregate(out, seeds):
    report = []
    for group in ("fixed", "targeted"):
        cases = [
            json.loads((out / str(seed) / group / "scores.json").read_text())["results"]
            for seed in seeds
        ]
        for n in ("2", "3", "4", "5"):
            # If no further shot was recommended, carry forward the last available result.
            comparisons = [r[n] if n in r else r[max(r)] for r in cases]
            row = dict(
                group=group,
                budget=int(n),
                shots=[len(c["views"]) for c in comparisons],
                streets=len(seeds),
                coverage=round(statistics.mean(c["coverage"] for c in comparisons), 4),
                seconds=round(statistics.median(c["seconds"] for c in comparisons), 4),
                inferred=sum(c["inferred"] for c in comparisons),
                review=sum(c["review"] for c in comparisons),
                issues=sum(len(c["issues"]) for c in comparisons),
            )
            for key, method in [
                ("control", "draft"),
                ("comparisons", "agree"),
                ("comparisons", "evidence"),
                ("comparisons", "draft"),
            ]:
                values = [v[key][method] for v in comparisons]
                total = {
                    k: sum(r[k] for r in values)
                    for k in ("matched", "proposals", "targets", "complete")
                }
                total["precision"] = round(
                    total["matched"] / max(total["proposals"], 1), 4
                )
                total["recall"] = round(total["matched"] / max(total["targets"], 1), 4)
                row[method if key == "comparisons" else "no_roof"] = total
            report.append(row)
    atomic_write_json(out / "summary.json", dict(seeds=seeds, scores=report))
    return report


def run(out, seeds, width=1664, samples=3):
    out.mkdir(exist_ok=True, parents=True)
    package = Path(__file__).parents[1]
    frozen = {
        str(f.relative_to(package)): sha256_file(f)
        for f in [
            *(package / "research").glob("*.py"),
            *(
                package / (p + ".py")
                for p in (
                    "observe",
                    "scout",
                    "survey",
                    "bays",
                    "frames",
                    "eaves",
                    "recipe",
                    "planting",
                )
            ),
        ]
    }
    spec = dict(frozen=frozen, seeds=seeds, width=width, samples=samples)
    path = out / "experiment.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Method or inputs changed. Choose a new experiment folder.")
    atomic_write_json(path, spec)
    for n, seed in enumerate(seeds):
        print("Street", seed, flush=True)
        trial(out, seed, out / "cache", width, samples)
        aggregate(out, seeds[: n + 1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(3101, 3107)))
    p.add_argument("--width", type=int, default=1664)
    p.add_argument("--samples", type=int, default=3)
    run(**vars(p.parse_args()))
