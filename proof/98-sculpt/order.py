"""An order-of-operations control for the smoothness of the moving limit surface."""

import argparse
import time
from target import SUBJECT, read, HOME, write, digest
from inspect_master import open_file, bpy


def trial(source, label):
    t0 = time.monotonic()
    out, base = HOME / label, HOME / source
    if out == base:
        raise ValueError("Choose new output")
    out.mkdir(exist_ok=True, parents=True)
    body, _ = open_file(base)
    if body.modifiers.keys() != ["Sculpt detail", "Deformation"]:
        raise ValueError("Start with the unmodified assembly")
    body.modifiers.move(1, 0)
    if body.modifiers.keys() != ["Deformation", "Sculpt detail"]:
        raise ValueError("Incompatible Blender modifier stack")
    path = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    data = read(base / "master.json")
    data["order"] = dict(
        parent=data["sha256"], source=source, mode="cage", seconds=time.monotonic() - t0
    )
    data["sha256"] = digest(path)
    write(out / "master.json", data)
    print("seconds", data["order"]["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="anatomy4")
    cli.add_argument("--label", required=True)
    trial(**vars(cli.parse_args()))
