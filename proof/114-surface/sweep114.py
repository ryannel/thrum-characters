"""Sample the whole reopened head, including independently tessellated parts."""

import argparse
from itertools import combinations
from time import monotonic
import numpy as np
from surface114 import OUT, valid, write, read, digest, HOME, SUBJECT, closed, volume
from resolution import Evaluator
from ribbons108 import schedule, blend
from bind107 import Stage


def probes(name, steps):
    folder = HOME / valid(name)
    doc = read(folder / "master.json")
    acts = schedule(read(folder / "recipes.json"))
    for a, b in combinations(acts, 2):
        yield (
            a + "_" + b,
            [blend(acts[a], acts[b], i / steps) for i in range(steps + 1)],
        )
    stage = Stage(doc["paired_arch"]["study"], "travel6")
    # Keep adjacent states in one independently driven path in order.
    # Do not sweep across an unrelated jump or between arbitrary controls.
    groups = {}
    for k in stage.names:
        root = k.split("/")
        key = (
            "/".join(root[:-1])
            if root[0] == "path"
            else "take" if root[0] == "take" else "individual"
        )
        groups.setdefault(key, []).append(stage.rec["states"][k]["controls"])
    for k, states in sorted(groups.items()):
        yield k, states


def run(tag, master, steps=31, levels=(0, 1, 2), gate=False):
    if not 4 <= steps <= 75 or not levels or len(set(levels)) != len(levels):
        raise ValueError("Check sweep schedule")
    out = OUT / valid(tag)
    out.mkdir()
    start = monotonic()
    groups = dict(probes(master, steps))
    file = out / "schedule.json"
    write(file, groups)
    e = Evaluator(master)
    summary = {}
    try:
        for lvl in levels:
            e.select(lvl)
            z = np.unique(e.tri[e.part == 5])
            t = e.tri[e.part == 5] - z[0]
            if not np.all(np.diff(z) == 1):
                raise ValueError("Check tongue ancestry")
            closed(t, len(z))
            V = volume(e.neutral[z], t)
            if V <= 0:
                raise ValueError("Check orientation")
            rows = {}
            for name, states in groups.items():
                previous = None
                failures = {}
                vols = []
                sweeps = 0
                changes = 0
                for i, state in enumerate(states):
                    rpt, p, tri = e.evaluate(state, previous=previous)
                    if previous is not None:
                        sweeps += 1
                    if any(j["count"] for j in rpt["paths"].values()):
                        failures[i] = rpt
                    changes += int(np.sum((tri[e.part == 5] - z[0] != t).any(1)))
                    vols.append(volume(p[z], t) / V - 1.0)
                    if name != "individual":
                        previous = p
                rows[name] = dict(
                    count=len(states),
                    intervals=sweeps,
                    failures=failures,
                    volume_fraction=vols,
                    diagonal_changes=changes,
                )
                print(
                    lvl,
                    name,
                    len(states),
                    sweeps,
                    len(failures),
                    round(float(max(map(abs, vols))), 5),
                    round(monotonic() - start, 2),
                    flush=True,
                )
            file_level = out / ("level%d.json" % lvl)
            write(file_level, rows)
            summary[lvl] = dict(
                n=sum(q["count"] for q in rows.values()),
                intervals=sum(q["intervals"] for q in rows.values()),
                failed=sum(len(q["failures"]) for q in rows.values()),
                file=digest(file_level),
            )
    finally:
        e.close()
    seconds = round(monotonic() - start, 2)
    write(
        out / "result.json",
        dict(
            master=master,
            file=e.sha,
            steps=steps,
            levels=summary,
            seconds=seconds,
            schedule=digest(file),
        ),
    )
    print(tag, seconds, summary)
    if gate and any(v["failed"] for v in summary.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("master")
    cli.add_argument("--steps", type=int, default=31)
    cli.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2])
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
