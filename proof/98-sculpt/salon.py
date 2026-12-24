"""Light a whole clay maquette in an inspection cyclorama after file reload."""

import argparse
import time
import numpy as np
from PIL import Image, ImageDraw
from studio import mat, font
from target import SUBJECT, HOME, digest, write
from inspect_master import open_file, evaluated
from atelier import configure, place, lamp
from master import AXES, material
import bpy


def cyclorama(scene, yaw):
    R = mat(yaw)
    arc = np.linspace(0.0, 0.5 * np.pi, 34)
    profile = (
        [(0.0, 3.8)]
        + list(zip(1.3 * (1 - np.cos(arc)), -0.85 - 1.3 * np.sin(arc)))
        + [(5.0, -2.15)]
    )
    points = np.array([[x, y, z] for y, z in profile for x in [-5.0, 5.0]]) @ R @ AXES.T
    f = [[i, i + 1, i + 3, i + 2] for i in range(0, len(points) - 2, 2)]
    mesh = bpy.data.meshes.new("Cove")
    mesh.from_pydata(points.tolist(), [], f)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    screen = bpy.data.objects.new("Cove", mesh)
    scene.collection.objects.link(screen)
    background = bpy.data.materials.new("Graphite")
    material(background, (0.071, 0.099, 0.125), 0.95)
    mesh.materials.append(background)


def setup(out, level, samples, width, height):
    body, rig = open_file(out)
    detail = body.modifiers["Sculpt detail"]
    if not 0 <= level <= detail.total_levels:
        raise ValueError("Check detail")
    detail.levels = min(2, level)
    detail.render_levels = level
    scene = bpy.context.scene
    camera = configure(scene, samples, width)
    scene.render.resolution_y = height
    camera.data.sensor_fit = "VERTICAL"
    camera.data.clip_end = 12
    scene.cycles.max_bounces = 4
    scene.cycles.adaptive_threshold = 0.016
    scene.view_settings.exposure = -1.32
    material(bpy.data.materials["Clay"], (0.39, 0.397, 0.414), 0.68)
    return scene, camera


def capture(
    label, tag, frame, yaw, pitch, light, width=670, height=1080, level=4, samples=20
):
    options = locals().copy()
    started = time.monotonic()
    out = HOME / label
    scene, eye = setup(out, level, samples, width, height)
    points = evaluated(frame, False) * 0.001
    R = mat(yaw, pitch)
    p = points @ R.T
    centre = (p.min(0) + p.max(0)) / 2.0
    focus = R.T @ centre
    span = max(np.ptp(p[:, 1]), np.ptp(p[:, 0]) * height / width) * 1.114
    eye.data.ortho_scale = span
    place(eye, focus, R[2] * 4.3)
    cyclorama(scene, yaw)
    key = R.T @ mat(light, -36)[:, 2]
    fill = R.T @ mat(-light * 0.82, -4)[:, 2]
    lamp(scene, "Key", focus, key * 2.33, 1.56, 146, (1.0, 0.945, 0.84))
    lamp(scene, "Fill", focus, fill * 2.13, 2.38, 53, (0.70, 0.83, 1.0))
    lamp(
        scene,
        "Edge",
        focus,
        R.T @ np.array([0.88, 1.01, -1.05]),
        0.98,
        98,
        (0.84, 0.93, 1.0),
    )
    lamp(
        scene,
        "Shoulder",
        focus,
        R.T @ np.array([-0.62, 1.54, -1.16]),
        1.25,
        69,
        (1.0, 0.915, 0.88),
    )
    output = out / (tag + ".png")
    scene.render.filepath = str(output)
    bpy.ops.render.render(write_still=True)
    stats = dict(
        seconds=time.monotonic() - started,
        options=options,
        span=float(span),
        focus=focus.tolist(),
        mesh=digest(out / SUBJECT.blend),
        picture=digest(output),
    )
    write(output.with_suffix(".json"), stats)
    print(tag, stats["seconds"], flush=True)


def sheet(label, keys, names, title, tag):
    folder = HOME / label
    frames = [Image.open(folder / (k + ".png")).convert("RGB") for k in keys]
    w, h = frames[0].size
    total = Image.new("RGB", (len(frames) * (w + 5) - 5, h + 144), (19, 30, 39))
    draw = ImageDraw.Draw(total)
    draw.text((28, 20), title, font=font(33, True), fill=(234, 235, 230))
    for j, (im, description) in enumerate(zip(frames, names, strict=True)):
        x = j * (w + 5)
        total.paste(im, (x, 81))
        draw.text(
            (x + 22, h + 99), description, font=font(25, True), fill=(194, 206, 214)
        )
    total.save(folder / (tag + ".jpg"), quality=96, subsampling=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=4)
    cli.add_argument("--height", type=int, default=1080)
    cli.add_argument("--samples", type=int, default=20)
    cli.add_argument("--tag", default="clayroom")
    params = cli.parse_args()
    cases = [(1, -29, 3.8, -52), (43, 18, 5, -46), (105, 131, 7.5, 48)]
    keys = [params.tag + str(i) for i in range(len(cases))]
    for key, case in zip(keys, cases):
        capture(
            params.label,
            key,
            *case,
            width=round(params.height * 0.636),
            height=params.height,
            samples=params.samples,
            level=params.level,
        )
    sheet(
        params.label,
        keys,
        ["01    Rest", "43    Reach", "105    Weight shift"],
        SUBJECT.title+"           •       Rigged clay study       /       Blender readback",
        params.tag,
    )
