"""Audit the live Blender rig on intermediate poses with fixed and changing diagonals."""

import argparse
from time import monotonic
from target import read, write, HOME
from correspond import BASE, valid, signature
from inspection.records import checksum
from resolution import Evaluator
from closed_stack import complete, interleave as intervals
from harness.lip_roll import Release
import numpy as np


def audit(master, tag, levels=(0, 1, 2), gate=False, interleave=False):
    begin = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    ev = Evaluator(master)
    doc = read(HOME / master / "master.json")
    if ev.sha != doc["sha256"]:
        raise ValueError("Check rig")
    roll = doc.get("wet_roll")
    if roll:
        file = BASE / valid(roll["fit"]) / "fit.json"
        if checksum(file) != roll["receipt"]:
            raise ValueError("Changed layer")
        release = Release(**read(file)["release"])
    source = intervals if interleave else complete
    states = list(source(ev.keys.keys(), ev.recipe))
    if len(states) != len(dict(states)):
        raise ValueError("Duplicate pose")
    report = dict(
        asset=ev.sha,
        interleave=interleave,
        master=master,
        controls=signature(states),
        poses=len(states),
        levels={},
    )
    failed = []
    try:
        for level in levels:
            tick = monotonic()
            ev.select(level)
            diff = 0.0
            rows = {}
            for i, (name, controls) in enumerate(states):
                trace, p, t = ev.evaluate(controls)
                paths = trace["paths"]
                row = dict(changed=trace["diagonal_changes"])
                for which, score in paths.items():
                    row[which] = score["count"]
                    if score["count"]:
                        failed.append((level, name, which, score["count"]))
                        row[which + "_details"] = score
                if roll:
                    w = np.array([ev.keys[k].value for k in roll["keys"]])
                    diff = max(diff, float(np.abs(w - release.weights(controls)).max()))
                    row["drive"] = w.tolist()
                rows[name] = row
                if i % 50 == 0:
                    print(
                        master,
                        level,
                        i,
                        "problems",
                        len(failed),
                        round(monotonic() - tick, 2),
                        flush=True,
                    )
            data = dict(
                poses=rows, peak_driver_error=diff, seconds=round(monotonic() - tick, 2)
            )
            if diff > 0.00002:
                raise ValueError("Driver mismatch")
            write(out / f"l{level}.json", data)
            report["levels"][str(level)] = dict(
                seconds=data["seconds"], sha=checksum(out / f"l{level}.json")
            )
            print(
                level,
                len(rows),
                data["seconds"],
                "failed",
                len(failed),
                failed[:3],
                flush=True,
            )
    finally:
        ev.close()
    report.update(failures=failed, seconds=round(monotonic() - begin, 3))
    write(out / "audit.json", report)
    if gate and failed:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("tag")
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2])
    cli.add_argument("--interleave", action="store_true")
    cli.add_argument("--gate", action="store_true")
    audit(**vars(cli.parse_args()))
