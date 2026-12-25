"""Sample a named action path and test the straight intervals between actual samples."""

import argparse
from time import monotonic
import numpy as np
from target import read, write, HOME, SUBJECT
from perform import setup, change
from path_probe import surface
from inspection.contacts import Contacts
from articulation100 import blend
from correspond import valid, BASE, checksum


def state(label, recipe, keys):
    if label == "rest":
        return {}
    if label in recipe["actions"]:
        return recipe["actions"][label]["controls"]
    if label not in keys or label.startswith("Corrective "):
        raise ValueError("Check endpoint control or recipe")
    if label == "mouthClose":
        return {label: 1.0, "jawOpen": 1.0}
    if label == "tongueOut":
        return {label: 1.0, "jawOpen": 0.68}
    return {label: 1.0}


def run(tag, master, paths, levels=(0, 1, 2), steps=100, gate=False):
    begin = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    src = HOME / valid(master)
    sha = checksum(src / SUBJECT.blend)
    if sha != read(src / "master.json")["sha256"]:
        raise ValueError("Check file")
    recipe = read(src / "recipes.json")
    failed = []
    summary = {}
    if (
        len(set(paths)) != len(paths)
        or len(set(levels)) != len(levels)
        or steps < 2
        or steps > 500
        or not paths
        or not levels
    ):
        raise ValueError("Check path samples")
    for level in levels:
        tick = monotonic()
        keys, _, _, _, _ = setup(src, level)
        ix, t, part, arch = surface(keys)
        report = {}
        with Contacts(change(keys, {})[ix], t) as tree:
            for path in paths:
                ends = path.split("/")
                if len(ends) != 2:
                    raise ValueError("Use start/end")
                a, b = (state(k, recipe, keys) for k in ends)
                rows = []
                prior = None
                for j in range(steps + 1):
                    x = j / steps
                    p = change(keys, blend(a, b, x))[ix].astype(float)
                    hit = arch.groups(tree.pairs(p))
                    sweep = arch.groups(tree.pairs(prior, p)) if j else {}
                    row = dict(t=x, contact=hit, interval=sweep)
                    if hit or sweep:
                        failed.append(dict(level=level, path=path, index=j, **row))
                    rows.append(row)
                    prior = p
                report[path] = rows
                print(
                    level,
                    path,
                    "failures",
                    sum(bool(r["contact"]) for r in rows),
                    "intervals",
                    sum(bool(r["interval"]) for r in rows),
                    "seconds",
                    round(monotonic() - tick, 2),
                    flush=True,
                )
        file = out / f"l{level}.json"
        write(file, report)
        summary[str(level)] = dict(
            seconds=round(monotonic() - tick, 2), receipt=checksum(file)
        )
    write(
        out / "audit.json",
        dict(
            master=master,
            sha=sha,
            recipe=checksum(src / "recipes.json"),
            paths=paths,
            steps=steps,
            levels=summary,
            failures=failed,
            seconds=round(monotonic() - begin, 2),
        ),
    )
    print(tag, len(failed), round(monotonic() - begin, 2), flush=True)
    if gate and failed:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("master")
    cli.add_argument("paths", nargs="+")
    cli.add_argument("--steps", type=int, default=100)
    cli.add_argument(
        "--levels", type=int, nargs="+", choices=[0, 1, 2], default=[0, 1, 2]
    )
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
