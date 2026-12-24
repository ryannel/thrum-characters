"""Update named artist controls while preserving the Multires and body stack."""

import argparse
import time
import numpy as np
from target import HOME, SUBJECT, read, write, digest
from inspect_master import open_file, bpy
from master import axes, write_coords, AXES


def run(master, layer, label):
    t0 = time.monotonic()
    out, src, data = [HOME / k for k in (label, master, layer)]
    if src == out or out == data or any(p.parent != HOME for p in (src, out, data)):
        raise ValueError("Choose distinct source and output")
    receipt = read(data / "motion.json")
    parent = HOME / receipt["source"]
    if (
        digest(parent / "face.npz") != receipt["controls"]
        or digest(parent / "level0.npz") != receipt["surface"]
    ):
        raise ValueError("Stale rehearsal")
    with np.load(parent / "face.npz") as f:
        before = dict(f)
    with np.load(data / "face.npz") as f:
        after = dict(f)
    if sorted(before) != sorted(after):
        raise ValueError("A channel disappeared")
    fields = [k for k in after if not np.array_equal(before[k], after[k])]
    if not fields:
        raise ValueError("No controls changed")
    body, rig = open_file(src)
    keys = body.data.shape_keys.key_blocks
    base = np.empty((len(keys[0].data), 3), dtype="f")
    keys[0].data.foreach_get("co", base.ravel())
    v = np.load(parent / "level0.npz")["v"]
    offset = base @ AXES - v
    if np.max(abs(offset - offset.mean(0))) > 3e-7:
        raise ValueError("Wrong master shape")
    readout = np.empty_like(base)
    for k in fields:
        key = keys[k]
        key.data.foreach_get("co", readout.ravel())
        if (
            np.max(abs((readout - base) @ AXES - before[k])) > 3e-7
            or not np.isfinite(after[k]).all()
        ):
            raise ValueError("Check existing channel " + k)
        write_coords(key.data, base + axes(after[k]))
    body.data.update()
    out.mkdir(exist_ok=True, parents=True)
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    report = read(src / "master.json")
    report["motion"] = dict(
        parent=report["sha256"],
        layer=digest(data / "face.npz"),
        controls=fields,
        seconds=round(time.monotonic() - t0, 3),
    )
    report["sha256"] = digest(file)
    write(out / "master.json", report)
    b, _ = open_file(out)
    for k in fields:
        b.data.shape_keys.key_blocks[k].data.foreach_get("co", readout.ravel())
        if np.max(abs((readout - base) @ AXES - after[k])) > 3e-7:
            raise ValueError("Reopened channel differs " + k)
    print("verified", fields, report["motion"]["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--master", required=True)
    cli.add_argument("--layer", required=True)
    cli.add_argument("--label", required=True)
    run(**vars(cli.parse_args()))
