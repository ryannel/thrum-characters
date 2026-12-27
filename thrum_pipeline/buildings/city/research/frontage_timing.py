"""Time the offline photograph-to-street command with prepared controls and empty caches."""

import argparse
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

from ..addresses import read
from ....receipts import atomic_write_json, sha256_file

ROOT = Path(__file__).resolve().parents[4]


def timed(log, args):
    begin = perf_counter()
    with log.open("w") as stream:
        subprocess.run(
            [sys.executable, str(ROOT / "thrum.py"), *args],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
            env={**os.environ, "THRUM_OFFLINE": "1"},
            cwd=ROOT,
        )
    return round(perf_counter() - begin, 4)


def sample(rules, folder, n, road):
    suffix = [] if road else ["--no-road"]
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        dest = Path(temp).resolve() / "study"
        source = dest / "proposed"
        street = source / "street"
        workload = [
            "frontage",
            rules,
            dest,
            "--desk",
            "--build",
            "--tiers",
            "--check",
            "--viewer",
            *suffix,
        ]
        cold = timed(folder / f"cold-{n}.log", workload)
        report = read(source / "report.json")
        info = read(street / "street.json")
        if report["issues"] or any(lot["cache_hit"] for lot in info["lots"]):
            raise ValueError("Invalid cold benchmark")
        hashes = {
            key: sha256_file(street / f"{key}.glb")
            for key in ("street", "block", "far")
        }
        cached = timed(folder / f"checked-{n}.log", workload)
        if not all(lot["cache_hit"] for lot in read(street / "street.json")["lots"]):
            raise ValueError("Rebuilt a lot during replay")
        replay = timed(
            folder / f"assets-{n}.log",
            [
                "street",
                source / "layout.json",
                source / "style.json",
                dest / "assets",
                "--cache",
                dest / "lots",
                "--tiers",
                *suffix,
            ],
        )
        for result in (street, dest / "assets"):
            for name, digest in hashes.items():
                if digest != sha256_file(result / f"{name}.glb"):
                    raise ValueError("Asset changed on replay")
        return dict(
            cold_s=cold,
            checks_replay_s=cached,
            assets_replay_s=replay,
            measurement_s=round(report["analysis_s"] + report["fit_s"], 4),
            compile_s=info["seconds"],
            hashes=hashes,
            openings=report["openings"],
            lots=report["count"],
            image_sha256=read(dest / "scan/evidence.json")["digest"],
        )


def benchmark(rules, out, runs=3, road=True):
    if runs < 1:
        raise ValueError("Supply the number of independent trials")
    out.mkdir(parents=True, exist_ok=False)
    trials = []
    for i in range(runs):
        value = sample(rules.resolve(), out, i + 1, road)
        if trials and value["hashes"] != trials[0]["hashes"]:
            raise ValueError("Repeats differ")
        trials.append(value)
        keys = [key for key in value if key.endswith("_s")]
        times = {k: round(median([r[k] for r in trials]), 4) for k in keys}
        print(i + 1, times, flush=True)
        atomic_write_json(
            out / "measurements.json",
            dict(
                rules_sha256=sha256_file(rules), road=road, runs=trials, medians=times
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rules", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--runs", type=int, default=3)
    cli.add_argument("--no-road", dest="road", action="store_false")
    benchmark(**vars(cli.parse_args()))
