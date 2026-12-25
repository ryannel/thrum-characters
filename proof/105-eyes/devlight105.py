"""Show the result of installing optics on development assets with weaker base lids."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image
from socket105 import (
    ACTORS,
    opened,
    read,
    valid,
    write,
    OUT,
    bpy,
    state,
    setpose,
    alignment,
    checksum,
)
from light105 import configure, place, lamp, mat, AXES, panel


def run(source, tag, pixels=348, level=2, samples=10):
    tick = monotonic()
    out = OUT / valid(tag)
    src = OUT / valid(source)
    out.mkdir()
    stats = {}
    for actor in ACTORS:
        sections = [[] for _ in range(4)]
        for after in [False, True]:
            cfg, body, rig, keys = opened(src, actor, after, level)
            body.modifiers["Sculpt detail"].render_levels = level
            scene = bpy.context.scene
            camera = configure(scene, samples, pixels)
            scene.cycles.max_bounces = 8
            scene.cycles.transmission_bounces = 6
            scene.render.resolution_y = round(pixels * 0.62)
            scene.render.threads = 5
            scene.render.use_persistent_data = True
            for obj in scene.objects:
                if "Optical assembly" in obj:
                    obj.hide_render = False
            camera.data.ortho_scale = 0.045
            focus = np.array(
                scene.objects["EyeRight"].matrix_world.translation
            ) @ AXES + [0.0, 0.0, 0.011]
            key = lamp(scene, "Light", focus, np.array([0.0, 0.0, 0.7]), 0.31, 9.7)
            fill = lamp(scene, "Fill", focus, np.array([0.0, 0.0, 0.7]), 0.68, 4.6)
            for i, (act, yaw, x, y, b, theta) in enumerate(
                [
                    ("rest", 3.0, 0.0, 0.0, 0.0, -50.0),
                    ("smile", 42.0, 0.0, 0.0, 0.0, 38.0),
                    ("rest", 63.0, -15.0, 10.0, 0.0, -18.0),
                    ("rest", 16.0, 15.0, -10.0, 1.0, 28.0),
                ]
            ):
                ctrl = state(
                    (
                        cfg.get("rest", {})
                        if act == "rest"
                        else cfg["recipes"][act]["controls"]
                    ),
                    x,
                    y,
                    b,
                )
                setpose(rig, keys, ctrl)
                interior = alignment(scene)
                r = mat(yaw, -2.0)
                place(camera, focus, r[2] * 1.2)
                place(key, focus, r.T @ mat(-theta, 27.0)[2] * 0.7)
                place(fill, focus, r.T @ np.array([0.22, 0.09, 0.75]))
                name = f"{actor}_{int(after)}_{i}"
                path = out / (name + ".png")
                scene.render.filepath = str(path)
                bpy.ops.render.render(write_still=True)
                stats[name] = dict(
                    actor=actor,
                    after=after,
                    controls=ctrl,
                    interior=interior,
                    angle=yaw,
                    light=theta,
                    source=checksum(src / (actor + ".json")),
                    image=checksum(path),
                )
                sections[i].append(
                    (
                        Image.open(path).convert("RGB"),
                        f"{actor}   {act}   {yaw:.0f}°   "
                        + ("closure" if b else "gaze" if x else ""),
                    )
                )
        panel(
            (
                "Stock lids",
                (
                    "Socket and optics"
                    if read(src / (actor + ".json")).get("preparation")
                    else "Added optics"
                ),
            ),
            (pixels, round(pixels * 0.62)),
            sections,
        ).save(out / (actor + ".jpg"), quality=97, subsampling=0)
        print(actor, round(monotonic() - tick, 2), flush=True)
    write(
        out / "render.json",
        dict(
            images=stats,
            level=level,
            samples=samples,
            pixels=pixels,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source")
    cli.add_argument("tag")
    cli.add_argument("--level", type=int, default=2)
    run(**vars(cli.parse_args()))
