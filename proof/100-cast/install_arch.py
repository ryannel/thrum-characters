"""Install the new rest arches and lining on a copy, then reopen and verify."""

from time import monotonic
import argparse
import numpy as np
from target import read, write, HOME, SUBJECT, digest
from cache100 import valid
from harness.arch_form import ArchFit
from canthus100 import shape
from master import AXES, axes, write_coords
from inspect_master import open_file, bpy


def change(body, ground, fit, rest, corrections):
    teeth = bpy.data.objects["Teeth"].data
    v = shape(teeth.vertices) @ AXES * 1.0e3 + [0.0, ground, 0.0]
    result = shape(teeth.vertices) + axes(0.001 * fit.change(v))
    write_coords(teeth.vertices, result)
    teeth.update()
    teeth["origin"] = (
        "Shared paired arch fitted at rest. Inferred posterior surfaces. Lower vertices follow Jaw."
    )
    data = body.data.shape_keys
    base = shape(data.key_blocks[0].data) + axes(0.001 * rest)
    for k in data.key_blocks:
        delta = rest + corrections.get(k.name, 0.0)
        write_coords(k.data, shape(k.data) + axes(0.001 * delta))
    write_coords(body.data.vertices, base)
    data.update_tag()
    body.data.update()
    return result, base


def install(label, wall, correct=None):
    tick = monotonic()
    root = HOME / valid(wall)
    trial = read(root / "trial.json")
    src = HOME / valid(trial["master"])
    out = HOME / valid(label)
    if src == out or out == root or (out / SUBJECT.blend).exists():
        raise ValueError("Choose a fresh master")
    if (
        digest(src / SUBJECT.blend) != trial["sha"]
        or digest(root / "wall.npy") != trial["wall"]
    ):
        raise ValueError("Changed inputs")
    recipe = read(src / "recipes.json")
    with np.load(HOME / recipe["options"]["src"] / "basis.npz") as f:
        ground = float(f["ground"])
    x = np.load(root / "wall.npy")
    corrections = {}
    if correct:
        add = HOME / valid(correct)
        rec = read(add / "changes.json")
        if rec["wall"] != trial["wall"] or digest(add / "changes.npz") != rec["file"]:
            raise ValueError("Check pose bank")
        with np.load(add / "changes.npz") as f:
            corrections = dict(f)
    body, _ = open_file(src)
    teeth, base = change(body, ground, ArchFit(**trial["fit"]), x, corrections)
    out.mkdir(exist_ok=True, parents=True)
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    report = read(src / "master.json")
    report["anterior"] = dict(
        parent=trial["sha"],
        source=src.name,
        fit=trial["fit"],
        wall=wall,
        correct=correct,
        seconds=round(monotonic() - tick, 2),
    )
    report["sha256"] = digest(file)
    write(out / "master.json", report)
    write(out / "recipes.json", dict(recipe, master=label))
    body, _ = open_file(out)
    err = max(
        abs(shape(bpy.data.objects["Teeth"].data.vertices) - teeth).max(),
        abs(shape(body.data.shape_keys.key_blocks[0].data) - base).max(),
    )
    if err > 5.0e-7:
        raise ValueError("Geometry changed on save")
    print("verified", label, err, round(monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--wall", required=True)
    cli.add_argument("--correct")
    install(**vars(cli.parse_args()))
