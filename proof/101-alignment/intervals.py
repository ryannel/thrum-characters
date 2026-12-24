"""Audit head contact in live and stable tessellations and between performed frames."""

import argparse
from collections import Counter
from time import monotonic
import numpy as np
from archive101 import CACHE
from cache100 import valid
from target import write, digest, HOME
from resolution import Evaluator
from passage import sequence, FPS
from gaze_matrix import aim


def run(master, label, levels, gate=False, start=0, end=None):
    if not levels or len(levels) != len(set(levels)) or start < 0:
        raise ValueError("Check levels and frame window")
    out = CACHE / valid(label)
    out.mkdir(exist_ok=False)
    tick = monotonic()
    x = Evaluator(master)
    frames = list(sequence(x.recipe["actions"]))
    stop = len(frames) if end is None else end
    if not 0 <= start < stop <= len(frames):
        raise ValueError("Check range")
    report = dict(
        master=master,
        sha=x.sha,
        recipe=digest(HOME / master / "recipes.json"),
        total=len(frames),
        start=start,
        stop=stop,
        fps=FPS,
        levels={},
    )
    failed = 0
    for level in levels:
        aim(x.rig, {})
        x.select(level)
        previous = None
        if start:
            state = frames[start - 1][2]
            aim(x.rig, state)
            previous = x.frame(state)[0]
        rows = []
        total = Counter()
        for i in range(start, stop):
            k, extreme, state = frames[i]
            aim(x.rig, state)
            d, p, _ = x.evaluate(state, previous=previous)
            current = {name: v["count"] for name, v in d["paths"].items()}
            sites = {
                name: sorted(v["sites"]) for name, v in d["paths"].items() if v["sites"]
            }
            rows.append(dict(frame=i, action=k, weights=state, endpoint=extreme, **d))
            previous = p
            for key, n in current.items():
                total[key] += int(n > 0)
            if sites:
                failed += 1
            if sites or extreme or i % 10 == 0:
                print(
                    level,
                    i,
                    k,
                    current,
                    sites,
                    round(monotonic() - tick, 2),
                    flush=True,
                )
        report["levels"][level] = dict(failed=dict(total), frames=rows)
        report.update(seconds=round(monotonic() - tick, 2), failed=failed)
        write(out / ("level" + str(level) + ".json"), report["levels"][level])
    x.close()
    write(
        out / "intervals.json",
        {**report, "levels": {i: v["failed"] for i, v in report["levels"].items()}},
    )
    print(label, failed, len(levels) * (stop - start), report["seconds"], flush=True)
    if gate and failed:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2])
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--end", type=int)
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
