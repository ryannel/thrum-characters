"""Separate globe intersections from a coarse eyelid crossing itself."""

import argparse
from time import monotonic
import numpy as np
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
from harness.entrance import norm


def wide_transfer(v, mesh, samples):
    p, caps, settings = carry(mesh, v, 0.0)
    yield "base", v
    skin = np.unique(mesh.tri[mesh.part == 1])
    for a, b in samples:
        q = p.copy()
        for side, cap in caps.items():
            w = settings[side]
            x = np.clip((norm(v[skin] - cap.center) / w.radius - a) / (b - a), 0.0, 1.0)
            y = (1.0 - x * x) ** 2 * w.lift
            q[skin] += y[:, None] * cap.axes[2]
        yield f"{round(a*100)}_{round(b*100)}", q


def run(
    tag,
    master="slip3",
    actions=("rest", "smile"),
    levels=(0,),
    extent="small",
    full=False,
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
    targets = [(0.0, 1.0), (0.35, 1.4), (0.7, 1.6), (1.0, 1.9), (1.2, 2.1), (1.5, 2.4)]

    def solve(v, mesh, scene, ix, where):
        return wide_transfer(v, mesh, targets)

    try:
        rows = score(scene, actions, turns, levels, [], full, solver=solve)
    finally:
        scene.close()
    report = dict(
        master=master,
        sha=scene.sha,
        branches=targets,
        rows=rows,
        summary=metrics(rows),
        seconds=round(monotonic() - start, 2),
    )
    write(out / "sweep.json", report)
    print(tag, report["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="slip3")
    cli.add_argument("--actions", nargs="+", default=("rest", "smile"))
    cli.add_argument("--levels", nargs="+", type=int, default=[0])
    cli.add_argument("--extent", choices=["small", "front", "all"], default="small")
    cli.add_argument("--full", action="store_true")
    run(**vars(cli.parse_args()))
