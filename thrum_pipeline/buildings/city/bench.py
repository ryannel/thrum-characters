"""Measure cold street, replay, one edit and single-building promotion in separate processes."""

from pathlib import Path
import argparse
import json
import subprocess
import sys
import os
from time import perf_counter
from ...receipts import atomic_write_json


def launch(measured, style, dest, cache, full=()):
    start = perf_counter()
    args = [
        sys.executable,
        "-m",
        "thrum_pipeline.buildings.city",
        str(measured),
        str(style),
        str(dest),
        "--cache",
        str(cache),
    ]
    if full:
        args += ["--full", *full]
    with (dest.parent / (dest.name + ".log")).open("w") as log:
        subprocess.run(
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            env={**os.environ, "THRUM_OFFLINE": "1"},
        )
    elapsed = perf_counter() - start
    report = json.loads((dest / "street.json").read_text())
    digests = {entry["id"]: entry["glb_sha256"] for entry in report["lots"]}
    new = [entry["id"] for entry in report["lots"] if not entry["cache_hit"]]
    record = dict(
        stage=dest.name,
        wall_s=round(elapsed, 4),
        compiler_s=report["seconds"],
        rebuilt=new,
        glb_sha256=report["glb_sha256"],
        lots=digests,
        bytes=report["bytes"],
        triangles=report["triangles"],
    )
    print(record["stage"], round(elapsed, 3), new, flush=True)
    return record


def benchmark(measured, style, out, hero="M03", all_houses=False):
    out.mkdir(exist_ok=True, parents=True)
    cache = out / "lots"
    if cache.exists():
        raise FileExistsError(
            "Use a fresh benchmark folder. Existing cache would bias cold measurements."
        )
    data = json.loads(style.read_text())
    lots = json.loads(measured.read_text())
    ids = [lot["id"] for lot in lots["lots"]]
    if all_houses:
        from .plan import plans

        plans(lots, data, ids)
    records = []

    def measure(name, file=style, full=()):
        records.append(launch(measured, file, out / name, cache, full))
        atomic_write_json(out / "timings.json", records)

    measure("shell")
    measure("replay")
    if records[0]["glb_sha256"] != records[1]["glb_sha256"] or records[1]["rebuilt"]:
        raise ValueError("Cache replay changed the street")
    first = data["lots"][0]
    first["label"] = (
        "THE  CORNER  SHOP"
        if first["label"] == "THE  GREEN  PANTRY"
        else "THE  GREEN  PANTRY"
    )
    alt = out / "edited-style.json"
    atomic_write_json(alt, data)
    measure("edited", alt)
    measure("mixed", full=(hero,))
    base = records[0]["lots"]
    for result, expected in [(records[2], [next(iter(base))]), (records[3], [hero])]:
        if (
            result["rebuilt"] != expected
            or [k for k in base if base[k] != result["lots"][k]] != expected
        ):
            raise ValueError("Unexpected lot rebuild")
    if all_houses:
        measure("furnished", full=ids)
        if records[-1]["rebuilt"] != [item for item in ids if item != hero]:
            raise ValueError("Expected only the remaining houses to compile")
        measure("furnished-replay", full=ids)
        if (
            records[-1]["rebuilt"]
            or records[-1]["glb_sha256"] != records[-2]["glb_sha256"]
        ):
            raise ValueError("Cache replay changed the furnished row")
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("measured", "style", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--hero", default="M03")
    p.add_argument(
        "--all-houses",
        action="store_true",
        help="Also furnish the remaining eligible shops and replay the whole row",
    )
    benchmark(**vars(p.parse_args()))
