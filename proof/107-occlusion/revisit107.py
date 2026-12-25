"""Replay a union of previously reported collision poses against an in-memory revision."""

from time import monotonic
from collections import defaultdict
import argparse
from bind107 import Stage
from data107 import valid, write, read, digest, OUT
from master107 import build
from resolution import Evaluator
from closed_stack import complete, interleave
from sweep_path import state
from articulation100 import blend
from correspond import BASE


def recorded(audits, ev):
    failures = defaultdict(dict)
    hashes = {}
    for tag in audits:
        file = BASE / valid(tag) / "audit.json"
        doc = read(file)
        hashes[tag] = digest(file)
        if "paths" in doc:
            for row in doc["failures"]:
                a, b = (state(n, ev.recipe, ev.keys) for n in row["path"].split("/"))
                t = row["t"]
                key = f"travel/{row['path']}/{t:g}"
                failures[row["level"]][key] = blend(a, b, t)
        else:
            method = interleave if doc["interleave"] else complete
            plan = dict(method(ev.keys.keys(), ev.recipe))
            for level, k, _, _ in doc["failures"]:
                failures[level][k] = plan[k]
    return failures, hashes


def run(
    tag,
    src,
    master="corneas2",
    audits=("archroll1", "archroll2", "archpaths2"),
    gate=False,
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    ev = Evaluator(master)
    doc = read(OUT / valid(src) / "bind.json")
    s = Stage(src, doc["travel"])
    plan, hashes = recorded(audits, ev)
    names = build(ev.body, s)
    results = {}
    try:
        for level in sorted(plan):
            rows = {}
            ev.select(level)
            for k, items in plan[level].items():
                stats, _, _ = ev.evaluate(items)
                rows[k] = {mode: r for mode, r in stats["paths"].items() if r["count"]}
            results[str(level)] = rows
            print(
                level,
                len(rows),
                sum(bool(v) for v in rows.values()),
                round(monotonic() - tick, 2),
                flush=True,
            )
    finally:
        ev.close()
    failed = sum(bool(v) for rows in results.values() for v in rows.values())
    write(
        out / "revisit.json",
        dict(
            master=master,
            prior=ev.sha,
            src=src,
            source=digest(OUT / src / "bind.json"),
            audits=hashes,
            keys=names,
            poses=results,
            failed=failed,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    if gate and failed:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("src")
    cli.add_argument("--master", default="corneas2")
    cli.add_argument(
        "--audits", nargs="+", default=["archroll1", "archroll2", "archpaths2"]
    )
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
