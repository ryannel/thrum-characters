"""Independently regenerate a furnished street from two recipes and compare the bytes.

Run as a separate process. The audit hook is process-wide. It catches Python network
calls, not arbitrary native I/O. For air-gapped builds disconnect the host as well.
"""

import argparse
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter


def disconnected(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError(f"Network request during offline build ({event})")


def replay(brief, baseline, report):
    os.environ["THRUM_OFFLINE"] = "1"
    sys.addaudithook(disconnected)
    from ..addresses import read
    from ..compile import compile_row
    from ....receipts import atomic_write_json, sha256_file

    original = read(baseline / "street.json")
    if original["glb_sha256"] != sha256_file(baseline / "street.glb"):
        raise ValueError("Invalid street digest")
    reference = {row["id"]: row for row in original["lots"]}
    with tempfile.TemporaryDirectory(prefix="replay-", dir=report.parent) as tmp:
        folder = Path(tmp)
        layout, style = brief / "layout.json", brief / "style.json"
        full = [k for k, v in reference.items() if v["mode"] == "full"]
        t = perf_counter()
        data = compile_row(
            layout,
            style,
            folder,
            full=full,
            road="Road" in reference,
            quay=bool(original.get("quay")),
        )
        elapsed = perf_counter() - t
        street = sha256_file(folder / "street.glb")
        checks = {}
        for lot in data["lots"]:
            root = folder / lot["path"]
            building = read(root / "building.json")
            matching = (
                reference[lot["id"]]["glb_sha256"]
                == sha256_file(root / "building.glb")
                == lot["glb_sha256"]
            )
            checks[lot["id"]] = dict(
                mode=lot["mode"],
                cache_hit=lot["cache_hit"],
                match=matching,
                glb_sha256=lot["glb_sha256"],
                triangles=lot["triangles"],
                spaces=len(building.get("rooms", [])),
                hinges=len(building.get("doors", {})),
            )
        passed = (
            street == original["glb_sha256"]
            and reference.keys() == checks.keys()
            and all(r["match"] and not r["cache_hit"] for r in checks.values())
        )
        result = dict(
            passed=passed,
            offline=True,
            seconds=round(elapsed, 4),
            source=original["glb_sha256"],
            replay=street,
            inputs={
                f.name: dict(bytes=f.stat().st_size, sha256=sha256_file(f))
                for f in (layout, style)
            },
            lots=checks,
        )
        atomic_write_json(report, result)
        print("Offline replay", passed, result["seconds"], street)
        if not passed:
            raise SystemExit(1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("brief", type=Path)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("report", type=Path)
    opt = cli.parse_args()
    opt.report.parent.mkdir(parents=True, exist_ok=True)
    replay(**vars(opt))
