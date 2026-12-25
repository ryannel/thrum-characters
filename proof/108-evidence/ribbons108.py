"""Sample every pair of expressive mouth controls on the live file, including the hidden sides of the lips."""

import argparse
from itertools import combinations
from time import monotonic
import numpy as np
from screens108 import OUT, valid, write, digest, ARCH
from cache100 import read
from target import HOME, SUBJECT
from perform import setup, change
from articulation100 import blend
from bind107 import Stage
from trace107 import masks, forbidden, tally
from inspection.contacts import Contacts


def schedule(recipe):
    targets = {k: r["controls"] for k, r in recipe["actions"].items()}
    active = {"rest": {}}
    known = set()
    for name, q in sorted(targets.items()):
        keys = [k for k, v in q.items() if k.startswith("Detail ") and v]
        if not keys:
            continue
        if len(keys) != 1 or q[keys[0]] != 1.0 or keys[0] in known:
            raise ValueError("Check independent expressions")
        active[name] = q
        known.add(keys[0])
    if len(known) < 2:
        raise ValueError("Missing expressive channels")
    return active


def run(
    tag,
    master,
    steps=25,
    levels=(0, 1, 2),
    targets=("travel6", "travel7", "travel8"),
    gate=False,
    keep=True,
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    folder = HOME / valid(master)
    doc = read(folder / "master.json")
    bind = doc["paired_arch"]
    study = valid(bind["study"])
    if (
        digest(folder / SUBJECT.blend) != doc["sha256"]
        or digest(ARCH / study / "bind.json") != bind["formula"]
    ):
        raise ValueError("Check installed shapes")
    recipe = read(folder / "recipes.json")
    acts = schedule(recipe)
    pairs = list(combinations(acts, 2))
    if not 4 <= steps <= 100 or not levels or len(set(levels)) != len(levels):
        raise ValueError("Check density")
    report = {}
    for level in levels:
        src = targets[level]
        s = Stage(study, src)
        m = s.m
        t = m["tri"]
        tags = masks(m)
        keys, *_ = setup(folder, level)
        names = bind["layers"]
        channels = s.doc["report"]["channels"]
        if len(names) != len(channels) or channels[0]:
            raise ValueError("Check controls")
        home = change(keys, {})[m["ix"]]
        expected = s.position(s.names.index("rest"))
        d = expected - home
        dental = m["teeth"]
        shift = d[dental].mean(0)
        if np.max(abs(d[dental] - shift)) > 0.003:
            raise ValueError("Check tooth indices")
        pos = []
        coeff = []
        table = []
        rows = {}
        with Contacts(m["rest"], t) as tree:
            for a, b in pairs:
                prev = None
                failures = []
                for j in range(steps + 1):
                    q = blend(acts[a], acts[b], j / steps)
                    p = change(keys, q)[m["ix"]].astype(float) + shift
                    if keep:
                        pos.append((p - m["rest"]).astype("f"))
                        coeff.append([keys[n].value for n in names])
                    table.append([a, b, j])
                    hit = forbidden(tree.pairs(p), tags)
                    swept = forbidden(tree.pairs(prev, p), tags) if j else hit[:0]
                    if len(hit) or len(swept):
                        failures.append(
                            dict(
                                index=j,
                                point=tally(hit, tags),
                                sweep=tally(swept, tags),
                            )
                        )
                    prev = p
                if failures:
                    rows[a + "/" + b] = failures
                print(
                    level, a, b, len(failures), round(monotonic() - tick, 2), flush=True
                )
        sha = None
        if keep:
            file = out / ("l" + str(level) + ".npz")
            np.savez_compressed(file, d=pos, coeff=coeff)
            sha = digest(file)
        report[str(level)] = dict(
            source=src,
            file=sha,
            travel=digest(ARCH / src / "travel.json"),
            failures=rows,
        )
        write(out / ("l" + str(level) + ".json"), report[str(level)])
    seconds = round(monotonic() - tick, 2)
    write(
        out / "samples.json",
        dict(
            master=master,
            sha=doc["sha256"],
            study=study,
            bind=bind["formula"],
            recipes=digest(folder / "recipes.json"),
            actions=acts,
            steps=steps,
            samples=table,
            levels=report,
            seconds=seconds,
        ),
    )
    count = [sum(map(len, row["failures"].values())) for row in report.values()]
    print(tag, len(table), count, seconds, flush=True)
    if gate and any(count):
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("master")
    cli.add_argument("--steps", type=int, default=25)
    cli.add_argument(
        "--levels", type=int, nargs="+", choices=[0, 1, 2], default=[0, 1, 2]
    )
    cli.add_argument("--gate", action="store_true")
    cli.add_argument("--no-cache", action="store_false", dest="keep")
    run(**vars(cli.parse_args()))
