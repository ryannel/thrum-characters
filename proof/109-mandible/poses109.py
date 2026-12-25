"""Evaluate the installed rig over a local jaw arc for every expressive target."""

import argparse
from time import monotonic
import numpy as np
from bind107 import Stage
from screens108 import valid, ARCH, write, read, digest
from target import HOME, SUBJECT
from perform import setup, change
from cache100 import ROOT

OUT = ROOT / ".cache/review109"
ACTIONS = ("aa", "ee", "labial", "bite", "smile")


def load(tag):
    out = OUT / valid(tag)
    doc = read(out / "study.json")
    poses = {}
    for a, h in doc["files"].items():
        f = out / (valid(a) + ".npz")
        if digest(f) != h:
            raise ValueError("Check posed data")
        with np.load(f) as z:
            poses[a] = dict(z)
    return doc, poses


def run(tag, master="fair2", level=1, actions=ACTIONS, limit=0.30, steps=40):
    out = OUT / valid(tag)
    out.mkdir()
    tick = monotonic()
    folder = HOME / valid(master)
    doc = read(folder / "master.json")
    recipes = read(folder / "recipes.json")
    rig = doc["paired_arch"]
    src = valid(rig["study"])
    travel = "travel" + str(6 + level)
    if (
        digest(folder / SUBJECT.blend) != doc["sha256"]
        or digest(ARCH / src / "bind.json") != rig["formula"]
    ):
        raise ValueError("Rig changed")
    if len(set(actions)) != len(actions) or not 1 <= steps <= 100 or not 0 < limit <= 1:
        raise ValueError("Check arc")
    keys, *_ = setup(folder, level)
    stage = Stage(src, travel)
    m = stage.m
    teeth = m["teeth"]
    upper = teeth[~m["moving"]]
    lower = teeth[m["moving"]]
    fixed = stage.position(stage.names.index("rest"))
    d = fixed - change(keys, {})[m["ix"]]
    shift = d[upper].mean(0)
    if np.max(abs(d[teeth] - shift)) > 0.003:
        raise ValueError("Check arch frame")
    files = {}
    for a in actions:
        control = recipes["actions"][a]["controls"]
        if any(v for k, v in control.items() if k.startswith("jaw") and k != "jawOpen"):
            raise ValueError("Other jaw controls in use")
        value = control.get("jawOpen", 0.0)
        q = [value] + [
            j / steps
            for j in range(steps + 1)
            if 1.0e-6 < abs(j / steps - value) <= limit + 1.0e-6
        ]
        states = []
        drive = []
        rotations = []
        for u in q:
            p = change(keys, dict(control, jawOpen=u))[m["ix"]] + shift
            if np.max(abs(p[upper] - fixed[upper])) > 0.003:
                raise ValueError("Maxillary motion")
            x = fixed[lower] - fixed[lower].mean(0)
            y = p[lower] - p[lower].mean(0)
            U, E, V = np.linalg.svd(x.T @ y)
            R = U @ V
            if np.linalg.det(R) <= 0 or np.max(abs(x @ R - y)) > 0.003:
                raise ValueError("Non-rigid mandibular row")
            states.append((p - fixed).astype("f"))
            drive.append([keys[k].value for k in rig["layers"]])
            rotations.append(R)
        file = out / (valid(a) + ".npz")
        np.savez_compressed(file, t=q, d=states, driver=drive, R=rotations)
        files[a] = digest(file)
        print(a, len(q), round(monotonic() - tick, 2), flush=True)
    write(
        out / "study.json",
        dict(
            files=files,
            master=master,
            sha=doc["sha256"],
            recipe=digest(folder / "recipes.json"),
            src=src,
            shape=rig["formula"],
            motion=digest(ARCH / travel / "travel.json"),
            level=level,
            travel=travel,
            steps=steps,
            limit=limit,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="fair2")
    cli.add_argument("--actions", nargs="+", default=ACTIONS)
    cli.add_argument("--level", type=int, choices=[0, 1, 2], default=1)
    cli.add_argument("--limit", type=float, default=0.3)
    cli.add_argument("--steps", type=int, default=40)
    run(**vars(cli.parse_args()))
