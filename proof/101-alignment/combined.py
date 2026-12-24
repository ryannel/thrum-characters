"""Preserve the editable body action, add the same facial passage and record a new copy."""

import argparse
from time import monotonic
from target import read
from installed import prepare
from inspect_master import open_file, bpy
from carrier import save
from gaze_matrix import aim
from passage import sequence, FPS
from inspection.records import signature


def take(recipe, length):
    delivery = [(name, controls) for name, _, controls in sequence(recipe)]
    if not len(delivery) <= length <= 1000:
        raise ValueError("Check body and expression duration")
    pad = length - len(delivery)
    return [("rest", {})] * (pad // 2) + delivery + [("rest", {})] * (pad - pad // 2)


def install(body, rig, track):
    # Keep both old actions available in the file. The actor can switch
    # either take independently. Never alter the parent file on disk.
    keys = body.data.shape_keys
    original = []
    for owner in (keys, rig):
        old = owner.animation_data.action
        if not old:
            raise ValueError("Expected animated body and expression controls")
        old.use_fake_user = True
        original.append(old.name)
        if owner == keys:
            owner.animation_data.action = None
        else:
            owner.animation_data.action = old.copy()
            owner.animation_data.action.name = "Movement with eye targets"
    for k in keys.key_blocks[1:]:
        if not k.name.startswith("Corrective "):
            k.value = 0.0
    editable = set(keys.key_blocks.keys())
    used = sorted(set().union(*(row for name, row in track)))
    if not set(used) <= editable or any(k.startswith("Corrective ") for k in used):
        raise ValueError("Control mismatch")
    pref = bpy.context.preferences.edit
    interpolation = pref.keyframe_new_interpolation_type
    try:
        pref.keyframe_new_interpolation_type = "LINEAR"
        for frame, (name, controls) in enumerate(track, 1):
            for channel in used:
                key = keys.key_blocks[channel]
                key.value = float(controls.get(channel, 0.0))
                if not key.keyframe_insert(
                    data_path="value", frame=frame, group="Delivery"
                ):
                    raise ValueError("Cannot write " + channel)
            aim(rig, controls)
            for eye in ("EyeLeft", "EyeRight"):
                p = rig.pose.bones[eye]
                if not p.keyframe_insert(
                    data_path="rotation_quaternion", frame=frame, group=eye
                ):
                    raise ValueError("Eye animation failed")
    finally:
        pref.keyframe_new_interpolation_type = interpolation
    keys.animation_data.action.name = "Expression, blink and speech"
    return original, used


def run(master, label):
    start = monotonic()
    cfg, src, out = prepare(master, label, "paired_take")
    body, rig = open_file(src)
    scene = bpy.context.scene
    if (
        scene.frame_start != 1
        or abs(scene.render.fps / scene.render.fps_base - FPS) > 1.0e-6
    ):
        raise ValueError("Check original take timebase")
    track = take(read(src / "recipes.json")["actions"], scene.frame_end)
    detail = body.modifiers["Sculpt detail"]
    level = detail.levels
    detail.levels = 0
    original, used = install(body, rig, track)
    scene.frame_set(1)
    detail.levels = level
    save(
        label,
        cfg,
        src,
        out,
        "paired_take",
        start,
        frames=len(track),
        fps=FPS,
        score=signature(track),
        controls=used,
        original=original,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    run(**vars(cli.parse_args()))
