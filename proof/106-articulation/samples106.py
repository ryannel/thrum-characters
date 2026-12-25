"""Evaluate the live clip and record both key samples and withheld subframes."""

import argparse
from time import monotonic
import numpy as np
from resolution import Evaluator
from passage import sequence, blend, aim, FPS
from trajectory106 import OUT, valid, digest, HOME, write, read
from inspection.arch_contacts import Attachments
from master import AXES


def run(tag, master="corneas2", level=0, steps=2):
    if steps not in (2, 4, 8) or level not in (0, 1, 2):
        raise ValueError("Check replay rate and resolution")
    out = OUT / valid(tag)
    out.mkdir()
    t0 = monotonic()
    path = HOME / valid(master)
    app = Evaluator(master)
    if app.sha != read(path / "master.json")["sha256"]:
        raise ValueError("Stale master")
    app.select(level)
    v, t, r = app.neutral, app.tri, app.part
    frames = list(sequence(app.recipe["actions"]))
    open_pose = app.frame({"jawOpen": 1.0})[0]
    arch = Attachments.from_open(v, t, r, open_pose)
    names = ["Head", "EyeLeft", "EyeRight", "Jaw"]
    origins = np.stack(
        [
            np.asarray(app.rig.data.bones[k].head_local) @ AXES * 1000 - app.center
            for k in names
        ]
    )
    sides = np.zeros(len(v), np.uint8)
    eye = np.unique(t[(r >= 1) & (r <= 3)])
    sides[eye] = np.where(v[eye, 0] > 0, 1, 2)
    sides[t[arch.side > 0]] = 3
    soft = np.zeros(len(v), bool)
    soft[t[(r == 0) | (r == 5)]] = True
    if np.any(sides[soft]) or not np.all(np.bincount(sides, minlength=4) > 100):
        raise ValueError("Check rig groups")
    if np.any(np.ptp(sides[t], axis=1)):
        raise ValueError("Mixed joints")
    np.savez(
        out / "mesh.npz",
        neutral=v,
        tri=t,
        part=r,
        parents=app.parent,
        joint=sides,
        origins=origins,
        soft=soft,
        side=arch.side,
        slot=arch.slot,
        center=app.center,
        roots=np.concatenate([q[0] for q in app.mapping.values()]),
    )
    count = (len(frames) - 1) * steps + 1
    stack = np.lib.format.open_memmap(
        out / "samples.npy", mode="w+", shape=(count, len(v), 3), dtype=np.float64
    )
    log = []
    previous = lastkey = None
    for i in range(count):
        j = i // steps
        u = i % steps / steps
        act, flag, ctrl = frames[j]
        if u:
            ctrl = blend(ctrl, frames[j + 1][2], u)
        aim(app.rig, ctrl)
        now, tri = app.frame(ctrl)
        stack[i] = now
        entry = dict(
            t=i / steps,
            action=act if not u else frames[j + 1][0],
            endpoint=bool(flag and not u),
            alternate=int(np.sum((tri != t).any(1))),
            controls=ctrl,
            contacts=arch.groups(app.tree.pairs(now)),
        )
        if i:
            entry["subframe"] = arch.groups(app.tree.pairs(previous, now))
        if not u:
            if j:
                entry["linear"] = arch.groups(app.tree.pairs(lastkey, now))
            lastkey = now
        if (
            entry["contacts"]
            or entry.get("subframe")
            or entry.get("linear")
            or i % 40 == 0
        ):
            print(
                i / steps,
                {
                    k: entry[k]
                    for k in ["contacts", "subframe", "linear"]
                    if entry.get(k)
                },
                round(monotonic() - t0, 2),
                flush=True,
            )
        previous = now
        log.append(entry)
    stack.flush()
    app.close()
    ledger = dict(
        master=master,
        file=app.sha,
        recipes=digest(path / "recipes.json"),
        names=names,
        level=level,
        fps=FPS,
        steps=steps,
        frames=log,
        mesh=digest(out / "mesh.npz"),
        samples=digest(out / "samples.npy"),
        seconds=round(monotonic() - t0, 2),
    )
    write(out / "samples.json", ledger)
    print(tag, len(v), len(t), count, ledger["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="corneas2")
    cli.add_argument("--level", type=int, default=0)
    cli.add_argument("--steps", type=int, default=2)
    run(**vars(cli.parse_args()))
