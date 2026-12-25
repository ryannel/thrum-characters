"""Put a physical corneal dome through real eye rotations and actual blinks."""

import argparse
from time import monotonic
from types import SimpleNamespace
import numpy as np
from cache100 import valid, ROOT, write, read
from inspection.contacts import Contacts, classify, by_type
from inspection.entrance_pupil import seat
from resolution import Evaluator
from gaze_matrix import aim, state, AIMS, EXTREME, LEVELS
from target import HOME
from glance100 import apertures

OUT = ROOT / ".cache/review105"


def region(scene):
    t, r = scene.tri, scene.part
    band = np.unique(t[r == 2])
    center = scene.neutral[band].mean(0)
    near = np.all(
        abs(scene.neutral[t].mean(axis=1) - center) < [64.0, 29.0, 44.0], axis=1
    )
    where = (
        (scene.parent >= 0) & np.isin(scene.parent, np.unique(scene.parent[near]))
    ) | ((r >= 1) & (r <= 3))
    ix = np.unique(t[where])
    return ix, where, center


def alternatives(v, mesh, seats):
    yield "base", v
    for d in seats:
        q, _ = seat(mesh, v, d)
        yield f"d{int(round(1000*d))}", q


def score(scene, actions, turns, levels, seats, full=False, solver=None):
    rows = []
    for level in levels:
        scene.select(level)
        ix, where, center = region(scene)
        fixed = np.searchsorted(ix, scene.tri[where])
        r = scene.part[where]
        mesh = SimpleNamespace(part=1 + r, tri=fixed)
        if not np.all(r < 4):
            raise ValueError("Check skin and eye selection")
        t0 = monotonic()
        for k in actions:
            for yaw, pitch in turns:
                for u in (LEVELS if full else (0.0, 0.5, 0.9, 1.0)):
                    ctrl = state(scene.states[k], yaw, pitch, u)
                    aim(scene.rig, ctrl)
                    points, faces = scene.frame(ctrl)
                    tri = np.searchsorted(ix, faces[where])
                    if not np.array_equal(ix[tri], faces[where]):
                        raise ValueError("Lost material order")
                    mesh.tri = tri
                    v = points[ix]
                    result = {}
                    samples = (
                        alternatives(v, mesh, seats)
                        if solver is None
                        else solver(v, mesh, scene, ix, where)
                    )
                    with Contacts(v, tri) as tree:
                        for name, p in samples:
                            a, _ = classify(r, tree.pairs(p))
                            row = dict(contacts=len(a), types=by_type(r, a))
                            if u == 1.0:
                                row.update(
                                    exposed=max(
                                        it["area"]
                                        for it in apertures(p, tri, r, center)
                                    )
                                )
                            if len(a):
                                stamp = np.unique(scene.parent[where][a])
                                row.update(parents=stamp[stamp >= 0].tolist())
                            result[name] = row
                    rows.append(
                        dict(
                            level=level,
                            act=k,
                            angles=[yaw, pitch],
                            blink=float(u),
                            scores=result,
                        )
                    )
            print(level, k, round(monotonic() - t0, 2), flush=True)
    return rows


def metrics(rows):
    result = {}
    for name in rows[0]["scores"]:
        values = [row["scores"][name] for row in rows]
        blocked = [r for r in rows if r["scores"][name]["contacts"]]
        leaks = [r for r in rows if r["scores"][name].get("exposed", 0.0) > 0.12]
        result[name] = dict(
            failed=len(blocked),
            leaks=len(leaks),
            peak=max(q["contacts"] for q in values),
            by_blink={
                str(u): sum(z["blink"] == u for z in blocked)
                for u in sorted(set(i["blink"] for i in rows))
            },
        )
        print(name, len(values), result[name], flush=True)
    return result


def run(
    tag,
    master="slip3",
    actions=("rest", "smile"),
    levels=(0, 2),
    seats=(0.0, 0.5, 0.9, 1.2, 1.45),
    full=False,
    extent="small",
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
    try:
        rows = score(scene, actions, turns, levels, seats, full)
    finally:
        scene.close()
    report = dict(
        master=master,
        sha=scene.sha,
        seats=seats,
        rows=rows,
        summary=metrics(rows),
        seconds=round(monotonic() - start, 2),
    )
    write(out / "closure.json", report)
    print(tag, report["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="slip3")
    cli.add_argument("--actions", nargs="+", default=("rest", "smile"))
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 2])
    cli.add_argument(
        "--seats", nargs="+", type=float, default=[0.0, 0.5, 0.9, 1.2, 1.45]
    )
    cli.add_argument("--extent", choices=["small", "front", "all"], default="small")
    cli.add_argument("--full", action="store_true")
    run(**vars(cli.parse_args()))
