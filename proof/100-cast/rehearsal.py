"""An editable, silent six-second take for the rig and skin, sampled at 24 fps.

The acting beats are authored tests of coarticulation, independent of the
observation IDs. Blink and gaze are tracks, not additional mouth targets.
"""

import argparse
import time
import numpy as np

from cache100 import valid
from target import HOME, SUBJECT, read, write, digest
from reach import END, FPS

BEATS = (
    (1, "Rest"),
    (10, "Look"),
    (27, "Concern"),
    (45, "Blink"),
    (55, "Press"),
    (65, "Open"),
    (76, "Round"),
    (85, "Seal"),
    (94, "Release"),
    (112, "Smile"),
    (132, "Blink again"),
    (145, "Resolve"),
)


def eased(t, *knots):
    if t <= knots[0][0]:
        return float(knots[0][1])
    for (a, lo), (b, hi) in zip(knots, knots[1:]):
        if t <= b:
            x = (t - a) / (b - a)
            return float(lo + x**2 * (3 - 2 * x) * (hi - lo))
    return float(knots[-1][1])


def weights(f):
    if not 1 <= f <= END:
        raise ValueError(f)
    # AA to OO is a genuine crossfade, not two independent pulses to rest.
    return {
        "sad": eased(f, (9, 0), (26, 1), (31, 0.94), (44, 0)),
        "aa": eased(
            f, (57, 0), (65, 1), (67, 0.94), (76, 0), (87, 0), (93, 0.61), (107, 0)
        ),
        "oo": eased(f, (67, 0), (76, 1), (78, 0.94), (84, 0)),
        "smile": eased(f, (95, 0), (112, 1), (118, 0.96), (143, 0)),
        "press": eased(
            f, (48, 0), (54, 0.56), (56, 0.55), (60, 0), (81, 0), (85, 0.46), (88, 0)
        ),
        "blink": eased(
            f,
            (42, 0),
            (45, 1),
            (46, 1),
            (50, 0),
            (129, 0),
            (132, 1),
            (133, 1),
            (138, 0),
        ),
    }


def direction(f):
    # Small saccades lead a slower change in head bearing.
    return (
        eased(
            f,
            (1, 0),
            (6, 0),
            (9, -11),
            (16, -4),
            (30, -4),
            (34, 6),
            (43, 3),
            (46, -3),
            (55, -2),
            (78, -2),
            (82, 5),
            (100, 3),
            (106, 0),
            (138, 0),
            (145, 0),
        ),
        eased(
            f,
            (1, 0),
            (6, 0),
            (9, -6),
            (25, -4),
            (34, 3),
            (47, 0),
            (75, 0),
            (82, 2),
            (96, 0),
        ),
        eased(
            f,
            (1, 0),
            (9, 0),
            (23, -6),
            (39, -4),
            (55, 2),
            (83, 3),
            (108, 5),
            (123, 4),
            (145, 0),
        ),
        eased(
            f,
            (1, 0),
            (12, 0),
            (26, 3),
            (46, 2),
            (61, -1),
            (80, 1),
            (104, -2),
            (128, -1),
            (145, 0),
        ),
        eased(f, (1, 0), (22, -2), (38, -2), (58, 0), (79, 1), (109, 2), (145, 0)),
    )


def combine(actions, mix):
    # During a blink the existing squint is smoothly replaced by full
    # bilateral closure. Do not mix the rejected consonant photograph.
    result = {}
    for key in ("smile", "sad", "aa", "oo"):
        for channel, v in actions[key]["controls"].items():
            result[channel] = result.get(channel, 0.0) + v * mix[key]
    for side in ("Left", "Right"):
        result["mouthPress" + side] = mix["press"]
        name = "eyeBlink" + side
        result[name] = mix["blink"] + (1 - mix["blink"]) * result.get(name, 0.0)
    if any(v < -1e-8 or v > 1 + 1e-8 for v in result.values()):
        raise ValueError("Unbounded performance mixture")
    return result


def animate(master, label, gesture=1.0, gaze=1.0):
    from inspect_master import open_file
    import bpy
    from rig_shapes import rotation
    from glance100 import pose

    start = time.monotonic()
    out, base = HOME / valid(label), HOME / valid(master)
    if out == base or END != 145 or FPS != 24:
        raise ValueError("Wrong sampling or destination")
    out.mkdir(exist_ok=True, parents=True)
    b, r = open_file(base)
    scene = bpy.context.scene
    mod = b.modifiers["Sculpt detail"]
    original = mod.levels
    mod.levels = 0
    data = b.data.shape_keys
    keys = data.key_blocks
    rec = read(base / "recipes.json")
    report = read(base / "master.json")
    stock = []
    for ob in (r, data):
        old = ob.animation_data.action
        stock.append(old.name)
        old.use_fake_user = True
        ob.animation_data.action = None
    for bone in r.pose.bones:
        bone.matrix_basis.identity()
    for key in keys[1:]:
        if not key.name.startswith("Corrective "):
            key.value = 0
    scene.frame_start, scene.frame_end, scene.render.fps = 1, END, FPS
    scene.render.fps_base = 1
    scene.timeline_markers.clear()
    for f, name in BEATS:
        scene.timeline_markers.new(name, frame=f)
    pref = bpy.context.preferences.edit
    interp = pref.keyframe_new_interpolation_type
    pref.keyframe_new_interpolation_type = "LINEAR"
    frames = []
    try:
        # Anonymous control curves must have the same keys even on the first
        # and last frame, including inactive directions.
        for f in range(1, END + 1):
            part = weights(f)
            w = combine(rec["actions"], part)
            yaw, pitch, turn, tilt, roll = direction(f)
            follow = pose(r, gaze * yaw, gaze * pitch, part["blink"])
            for name in keys.keys():
                if name.startswith("eyeLook"):
                    w[name] = follow.get(name, 0.0)
            for name, v in w.items():
                keys[name].value = v
                keys[name].keyframe_insert("value", frame=f, group="Facial controls")
            for name, gain in (("Head", 0.72), ("Neck", 0.28)):
                rotation(r, name, np.array([tilt, turn, roll]) * gesture * gain)
            for bone in ("Neck", "Head", "EyeLeft", "EyeRight"):
                r.pose.bones[bone].keyframe_insert(
                    "rotation_quaternion", frame=f, group=bone
                )
            frames.append(dict(frame=f, blend=part, weights=w))
    finally:
        pref.keyframe_new_interpolation_type = interp
    for ob, title in ((r, "Gaze and head"), (data, "Expression and articulation")):
        ob.animation_data.action.name = f"{SUBJECT.title} - {title}"
    scene.frame_set(1)
    mod.levels = original
    dest = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)
    write(
        out / "take.json",
        dict(frames=frames, fps=FPS, beats=BEATS, gaze=gaze, gesture=gesture),
    )
    report["rehearsal"] = dict(
        parent=report["sha256"],
        master=master,
        original_actions=stock,
        take=digest(out / "take.json"),
        seconds=round(time.monotonic() - start, 3),
    )
    report["sha256"] = digest(dest)
    write(out / "master.json", report)
    write(out / "recipes.json", dict(rec, master=label))
    print(report["rehearsal"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--master", default="fold9")
    cli.add_argument("--label", required=True)
    cli.add_argument("--gesture", type=float, default=1.0)
    cli.add_argument("--gaze", type=float, default=1.0)
    animate(**vars(cli.parse_args()))
