"""Evaluate orbital edits directly on a working copy of the speaking rig."""

import argparse
import time
import numpy as np
from target import HOME, SUBJECT, write, read, digest
from inspect_master import open_file, bpy
from master import AXES, axes, write_coords
from harness.canthus import turn
from harness.surface import ratio
from harness.elastic import all_halves, limit_operator
from cache100 import valid


def shape(a):
    x = np.empty((len(a), 3), "f")
    a.foreach_get("co", x.ravel())
    return x.astype("d")


def geometry(v, q, d):
    L = limit_operator(q, len(v))
    t = all_halves(q)
    return [float(ratio(x, x + y, t).min()) for x, y in ((v, d), (L @ v, L @ d))]


def apply(body, shifts, follow, admit, lift):
    keys = body.data.shape_keys.key_blocks
    full = sum(shifts.values())
    original = shape(keys[0].data)
    for key in keys:
        d = full
        for side, shift in shifts.items():
            if key.name == "eyeBlink" + side:
                d = full - shift
        if d.any():
            write_coords(key.data, shape(key.data) + axes(d))
    if follow:
        for side in shifts:
            for direction, other, keep, mix in (
                ("Down", "eyeBlink", 0.43, 0.252),
                ("Up", "eyeWide", lift - admit * 0.48, admit),
            ):
                target = keys["eyeLook" + direction + side]
                t = shape(target.data)
                base = shape(keys[0].data)
                new = (
                    base
                    + (t - base) * keep
                    + (shape(keys[other + side].data) - base) * mix
                )
                write_coords(target.data, t + (new - t) * follow)
    write_coords(body.data.vertices, original + axes(full))
    body.data.shape_keys.update_tag()
    body.data.update()


def run(
    label, master, source, medial, lateral, margin, follow=0.0, admit=0.32, lift=0.8
):
    options = locals().copy()
    t = time.monotonic()
    out, base, src = [HOME / valid(s) for s in (label, master, source)]
    if out in (base, src):
        raise ValueError("Use a new label")
    body, rig = open_file(base)
    keys = body.data.shape_keys.key_blocks
    data = np.load(src / "level0.npz")
    v, q = data["v"], data["q"]
    eyes = np.load(src / "blink.npz")
    error = shape(keys[0].data) @ AXES - v
    if np.max(abs(error - error.mean(0))) > 4.0e-7:
        raise ValueError("Incorrect base")
    shifts = {}
    for side, sign in (("Left", 1), ("Right", -1)):
        c, r = eyes[side]
        shifts[side] = turn(
            v, q, eyes[side + "rings"], c, r, sign, medial, lateral, margin
        )
    from harness.rebase import local_fit, safe_step

    for side in shifts:
        change, _ = local_fit(v, q, shifts[side], 0.44)
        amount, _ = safe_step(v, q, change, 0.35)
        shifts[side] = change * amount
    d = sum(shifts.values())
    floors = geometry(v, q, d)
    print("areas", floors, "max mm", np.linalg.norm(d, axis=1).max() * 1e3, flush=True)
    if min(floors) <= 0.15:
        raise ValueError("Folded rim")
    apply(body, shifts, follow, admit, lift)
    out.mkdir(exist_ok=True, parents=True)
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    report = read(base / "master.json")
    report["eyes"] = dict(
        parent=report["sha256"],
        options=options,
        floors=floors,
        seconds=round(time.monotonic() - t, 3),
    )
    report["sha256"] = digest(file)
    write(out / "master.json", report)
    b, _ = open_file(out)
    if (
        np.abs(shape(b.data.shape_keys.key_blocks[0].data) @ AXES - v - error - d).max()
        > 3e-7
    ):
        raise ValueError("Reloaded cage changed")
    print(label, floors, report["eyes"]["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--master", default="fibres")
    cli.add_argument("--source", default="balanced")
    cli.add_argument("--medial", type=float, default=1.0)
    cli.add_argument("--lateral", type=float, default=1.0)
    cli.add_argument("--admit", type=float, default=0.32)
    cli.add_argument("--follow", type=float, default=0.0)
    cli.add_argument("--lift", type=float, default=0.8)
    cli.add_argument("--margin", type=float, default=0.75)
    run(**vars(cli.parse_args()))
