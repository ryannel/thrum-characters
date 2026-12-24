"""Light a saved action at portrait macro scale without changing the saved scene."""

import argparse
from time import monotonic
import numpy as np
from atelier import configure, place, lamp
from inspect_master import bpy
from master import AXES
from perform import setup, change
from studio import mat
from target import read, write, digest, HOME, SUBJECT
from cache100 import valid
from archive101 import CACHE
from gaze_matrix import aim


def run(
    master,
    label,
    action="smile",
    focus="right",
    yaw=29.0,
    pitch=6.0,
    level=4,
    pixels=646,
    samples=18,
    lights=(62.0, -57.0),
):
    start = monotonic()
    path = HOME / valid(master)
    sha = digest(path / SUBJECT.blend)
    if sha != read(path / "master.json")["sha256"]:
        raise ValueError("Check file")
    dest = CACHE / valid(label)
    dest.mkdir(exist_ok=False)
    poses = read(path / "recipes.json")["actions"]
    controls = {} if action == "rest" else poses[valid(action)]["controls"]
    keys, rig, v, t, r = setup(path, level)
    aim(rig, controls)
    change(keys, controls)
    body = bpy.data.objects["Master"]
    body.modifiers["Sculpt detail"].render_levels = level
    scene = bpy.context.scene
    camera = configure(scene, samples, pixels)
    center = np.mean(
        [
            np.array(bpy.data.objects["Eye" + s].matrix_world.translation) @ AXES
            for s in ("Left", "Right")
        ],
        axis=0,
    )
    if focus in ("left", "right"):
        sign = 1 if focus == "left" else -1
        target = center + [sign * 0.043, 0.0, 0.007]
        width = 0.064
    elif focus == "brow":
        target = center + [0.0, 0.032, 0.003]
        width = 0.14
    elif focus == "mouth":
        target = center + [0.0, -0.063, 0.005]
        width = 0.098
    elif focus == "face":
        target = center + [0.0, -0.027, -0.008]
        width = 0.185
    else:
        raise ValueError("Unknown interest")
    camera.data.ortho_scale = width
    scene.render.resolution_y = round(pixels * (1.16 if focus == "face" else 0.70))
    R = mat(yaw, pitch)
    place(camera, target, R[2] * 1.2)
    # Fixed world-size studio. Keep illumination comparisons free of material edits.
    key = lamp(scene, "Vertical rake", target, R[2] * 0.7, 0.29, 10.6)
    lamp(
        scene,
        "Fill",
        target,
        R.T @ np.array([0.22, 0.09, 0.75]),
        0.76,
        3.8,
        (0.87, 0.94, 1.0),
    )
    lamp(scene, "Contour", target, R.T @ np.array([-0.36, 0.49, -0.40]), 0.43, 6.1)
    records = []
    for i, angle in enumerate(lights):
        place(key, target, R.T @ mat(-17.0, -angle)[:, 2] * 0.70)
        output = dest / (str(i) + ".png")
        scene.render.filepath = str(output)
        bpy.ops.render.render(write_still=True)
        records.append(dict(angle=angle, image=output.name, sha=digest(output)))
    elapsed = round(monotonic() - start, 2)
    write(
        dest / "relight.json",
        dict(
            master=master,
            file=sha,
            action=action,
            pose=controls,
            yaw=yaw,
            pitch=pitch,
            focus=focus,
            width_m=width,
            pixels=pixels,
            level=level,
            samples=samples,
            lights=records,
            seconds=elapsed,
        ),
    )
    print(master, focus, action, len(records), elapsed, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--action", default="smile")
    cli.add_argument(
        "--focus", choices=("right", "left", "brow", "mouth", "face"), default="right"
    )
    for k, v in [
        ("yaw", 29.0),
        ("pitch", 6.0),
        ("level", 4),
        ("pixels", 646),
        ("samples", 18),
    ]:
        cli.add_argument("--" + k, type=type(v), default=v)
    cli.add_argument("--lights", nargs="+", type=float, default=[62.0, -57.0])
    run(**vars(cli.parse_args()))
