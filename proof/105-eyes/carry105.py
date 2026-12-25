"""Paired lid and dome displacement on a previously evaluated eye patch."""

from time import monotonic
import argparse
from dataclasses import asdict
from closure105 import (
    score,
    metrics,
    valid,
    write,
    OUT,
    Evaluator,
    AIMS,
    EXTREME,
    read,
    HOME,
)
from harness.corneal_lid import carry


def run(
    tag,
    master="slip3",
    actions=("rest", "smile"),
    levels=(0, 2),
    extent="small",
    full=False,
    single=False,
):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    scene = Evaluator(master)
    if scene.sha != read(HOME / valid(master) / "master.json")["sha256"]:
        raise ValueError("Wrong master")
    turns = {
        "small": [(0, 0), (-16, 14), (16, -14)],
        "front": [(0, 0)],
        "all": AIMS + EXTREME,
    }[extent]
    targets = {"travelling": (1.0, 1.0)}
    if not single:
        targets.update(
            dome=(0.0, 1.0), soft=(0.8, 1.0), short=(1.0, 0.90), broad=(1.0, 1.10)
        )
    shapes = {}

    def solve(v, mesh, scene, ix, where):
        yield "base", v
        for name, (amount, width) in targets.items():
            w, caps, s = carry(mesh, v, amount, width)
            if name not in shapes:
                shapes[name] = {k: asdict(h) for k, h in s.items()}
            for k, initial in shapes[name].items():
                if max(abs(x - initial[i]) for i, x in asdict(s[k]).items()) > 0.02:
                    raise ValueError("Support should travel rigidly")
            yield name, w

    try:
        rows = score(scene, actions, turns, levels, [], full, solver=solve)
    finally:
        scene.close()
    report = dict(
        master=master,
        sha=scene.sha,
        branches=targets,
        supports=shapes,
        rows=rows,
        summary=metrics(rows),
        seconds=round(monotonic() - start, 2),
    )
    write(out / "sweep.json", report)
    print(tag, shapes["travelling"], report["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="slip3")
    cli.add_argument("--actions", nargs="+", default=("rest", "smile"))
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 2])
    cli.add_argument("--extent", choices=["small", "front", "all"], default="small")
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--single", action="store_true")
    run(**vars(cli.parse_args()))
