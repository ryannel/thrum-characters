"""Path trace the actual saved optics at multiple bearings and eye poses."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image
from atelier import configure, place, lamp
from master import AXES
from inspect_master import bpy
from target import read, write, HOME, SUBJECT, digest
from cache100 import valid
from studio import mat
from perform import setup, change
from closure105 import OUT
from gaze_matrix import aim, state
from smile104 import panel

ACTIONS = {
    "front": ("rest", 0.0, 0.0, 0.0, 0.0, 0.0, -48.0),
    "near": ("rest", 38.0, 5.0, 0.0, 0.0, 0.0, 39.0),
    "side": ("rest", 73.0, -3.0, 0.0, 0.0, 0.0, 13.0),
    "smile": ("smile", 32.0, 4.0, 0.0, 0.0, 0.0, -53.0),
    "turn": ("smile", 46.0, -7.0, -14.0, 8.0, 0.0, 47.0),
    "blink": ("rest", 35.0, 8.0, 15.0, -12.0, 0.51, -18.0),
    "seal": ("rest", 72.0, 3.0, 15.0, -12.0, 1.0, 30.0),
    "low": ("smile", 15.0, -18.0, -11.0, 9.0, 0.0, -18.0),
}


def stage(master, level, pixels, samples, side, width):
    folder = HOME / valid(master)
    cfg = read(folder / "master.json")
    keys, rig, _, _, _ = setup(folder, level)
    body = bpy.data.objects["Master"]
    body.modifiers["Sculpt detail"].render_levels = level
    scene = bpy.context.scene
    camera = configure(scene, samples, pixels)
    scene.cycles.max_bounces = 8
    scene.cycles.transmission_bounces = 6
    interior = cfg.get("corneal_surface", {}).get("optical_interior", False)
    chambers = [o for o in scene.objects if "Optical assembly" in o]
    if len(chambers) != (2 if interior else 0):
        raise ValueError("Check optical contents")
    for obj in chambers:
        obj.hide_render = False
    scene.render.resolution_y = round(pixels * 0.62)
    scene.render.threads = 6
    camera.data.ortho_scale = width * 0.001
    eye = bpy.data.objects["Eye" + side]
    center = np.array(eye.matrix_world.translation) @ AXES
    focus = center + [0.0, 0.0, 0.011]
    key = lamp(scene, "Moving light", focus, np.array([0.0, 0.0, 0.7]), 0.31, 9.7)
    bounce = lamp(
        scene,
        "Quiet fill",
        focus,
        np.array([0.0, 0.0, 0.7]),
        0.63,
        3.8,
        (0.87, 0.94, 1.0),
    )
    rim = lamp(scene, "Edge light", focus, np.array([0.0, 0.0, 0.7]), 0.32, 6.1)
    recipes = read(folder / "recipes.json")["actions"]

    def set_pose(name, override=None, controls=None):
        k, y, p, u, v, a, theta = override or ACTIONS[name]
        ctrl = (
            state({} if k == "rest" else recipes[k]["controls"], u, v, a)
            if controls is None
            else controls
        )
        aim(rig, ctrl)
        change(keys, ctrl)
        r = mat(y if side == "Right" else -y, p)
        place(camera, focus, r[2] * 1.2)
        place(key, focus, r.T @ mat(-theta, 27.0)[2] * 0.7)
        place(bounce, focus, r.T @ np.array([0.22, 0.09, 0.75]))
        place(rim, focus, r.T @ np.array([-0.36, 0.49, -0.40]))
        return dict(pose=k, controls=ctrl, yaw=y, pitch=p, theta=theta)

    return cfg["sha256"], scene, set_pose


def run(
    tag,
    masters=("slip3", "corneas2"),
    poses=("front", "near", "side"),
    side="Right",
    level=2,
    pixels=480,
    samples=12,
    width=46.0,
):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    rows = {}
    grid = {k: [] for k in poses}
    for master in masters:
        sha, scene, pose = stage(master, level, pixels, samples, side, width)
        rows[master] = dict(sha=sha, poses={})
        for name in poses:
            row = pose(name)
            path = out / (master + "_" + name + ".png")
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            rows[master]["poses"][name] = dict(row, file=path.name, image=digest(path))
            grid[name].append(
                (Image.open(path).convert("RGB"), name + "   /   " + side.lower())
            )
            print(master, name, round(monotonic() - start, 2), flush=True)
    h = round(pixels * 0.62)
    panel(masters, (pixels, h), [grid[k] for k in poses]).save(
        out / "relit.jpg", quality=97, subsampling=0
    )
    write(
        out / "render.json",
        dict(
            masters=rows,
            side=side,
            level=level,
            pixels=pixels,
            samples=samples,
            width=width,
            seconds=round(monotonic() - start, 2),
        ),
    )
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--masters", nargs="+", default=("slip3", "corneas2"))
    cli.add_argument(
        "--poses", choices=list(ACTIONS), nargs="+", default=("front", "near", "side")
    )
    cli.add_argument("--side", choices=["Left", "Right"], default="Right")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--width", type=float, default=46.0)
    cli.add_argument("--samples", type=int, default=12)
    cli.add_argument("--pixels", type=int, default=480)
    run(**vars(cli.parse_args()))
