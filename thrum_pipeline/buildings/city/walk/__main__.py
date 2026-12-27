"""Build the standalone continuous walking viewer for a furnished street."""

import argparse
from pathlib import Path
import subprocess
from time import perf_counter
import zlib
from .grid import build, load
from .access import inspect
from ....receipts import atomic_write_json, atomic_write_bytes


def package(street, out, opposite=None, check_only=False):
    started = perf_counter()
    records = [load(street)]
    if opposite:
        records.append(load(opposite, -1))
    out.mkdir(parents=True, exist_ok=True)
    data, grids = build(records)
    result = inspect(data, grids, out)
    result["seconds"] = round(perf_counter() - started, 4)
    result["sources"] = [row["sha"] for row in data["rows"]]
    result["hinges"] = sum(len(h["doors"]) for h in data["lots"])
    atomic_write_json(out / "access.json", result)
    atomic_write_json(out / "index.json", data)
    atomic_write_bytes(
        out / "fields.deflate",
        zlib.compress(b"".join(m.raw.tobytes() for m in grids), 6),
    )
    print(result, flush=True)
    if not result["passed"]:
        raise ValueError("Check disconnected destinations in access.json")
    subprocess.run(["node", str(Path(__file__).with_name("probe.mjs")),str(out)],check=True)
    if not check_only:
        subprocess.run(
            [
                "node",
                str(Path(__file__).with_name("pack.mjs")),
                str(out),
                *[str(r[0]) for r in records],
            ],
            check=True,
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("street", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--opposite", type=Path)
    cli.add_argument("--check-only", action="store_true")
    package(**vars(cli.parse_args()))
