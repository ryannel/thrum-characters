"""Separate leg shape loss from upper-body clearance on the original performance."""

import argparse
from time import monotonic
from target import read, write, digest, SUBJECT
from installed import prepare
from rig_shapes import drivers
from inspect_master import bpy, open_file


def apply(body, dual=True):
    """Only retire the six generated leg channels. Some other correctives
    are essential for eye, mouth or expression motion.
    """
    names = {
        f"Corrective {side}{k} {action}"
        for side in ("Left", "Right")
        for k, action in (("UpLeg", "Flex"), ("Leg", "Bend"), ("Foot", "Flex"))
    }
    active = set()
    for k in drivers(body):
        if k.name in names:
            k.mute = True
            active.add(k.name)
    if active != names:
        raise ValueError("Check body corrective basis")
    body.modifiers["Deformation"].use_deform_preserve_volume = dual
    body.data.update()
    return sorted(names)


def save(label, cfg, src, out, kind, start, **params):
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    out.mkdir()
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    stats = dict(
        parent=src.name,
        prior=cfg["sha256"],
        seconds=round(monotonic() - start, 2),
        **params,
    )
    write(out / "master.json", dict(cfg, sha256=digest(file), **{kind: stats}))
    if (src / "recipes.json").exists():
        write(out / "recipes.json", dict(read(src / "recipes.json"), master=label))
    print(SUBJECT.stem, label, stats["seconds"], flush=True)


def run(master, label, linear=False):
    tic = monotonic()
    cfg, src, out = prepare(master, label, "lower_limb")
    body, rig = open_file(src)
    muted = apply(body, not linear)
    save(label, cfg, src, out, "lower_limb", tic, muted=muted, dual=not linear)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--linear", action="store_true")
    run(**vars(cli.parse_args()))
