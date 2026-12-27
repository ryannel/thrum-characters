"""Render a silent three-shot review of the reloaded package with Cycles and ffmpeg."""

import argparse
import json
from math import cos, radians, sin
from pathlib import Path
import subprocess

import bpy
from mathutils import Vector

from ..receipts import sha256_file
from .review import look, setup


def ease(t):
    x = max(0, min(1, t))
    return x * x * (3 - 2 * x)


def film(directory, width=960, samples=5, fps=24):
    directory = directory.resolve()
    data = json.loads((directory / "building.json").read_text())
    path = directory / "building.glb"
    if data["glb_sha256"] != sha256_file(path):
        raise ValueError("Stale companion")
    frames = directory / f"frames-{data['glb_sha256'][:12]}-{width}-{samples}-{fps}"
    frames.mkdir(exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    scene, sun = setup(width, samples)
    scene.render.use_persistent_data = True
    scene.render.resolution_y = 2 * round(width * 9 / 32)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 12
    s = data["design"]
    b = s["depth"] / 2
    d = max(s["width"] * 0.8, b, s["eaves"] + s["rise"])
    x = next(a["center"] for a in s["walls"]["front"] if a["kind"] == "door")
    for frame in range(10 * fps):
        dest = frames / f"{frame:04}.png"
        if dest.exists():
            continue
        t = frame / fps
        if t < 3.5:
            u = t / 3.5
            angle = radians(53 - 35 * u)
            eye = (4.25 * d * sin(angle), -4.25 * d * cos(angle), 7.8 - u * 4.4)
            aim = (0, -0.55, 2.88)
            lens = 46
            light = (-1.36 + 1.23 * u, 0.6 + 0.65 * u, -0.83)
        elif t < 6.5:
            u = (t - 3.5) / 3
            eye = (x - 0.83 + 0.96 * u, -b - 5.8 + 1.38 * u, 1.66)
            aim = (x, -b, 1.72)
            lens = 28
            light = (-0.86, 1, -0.77)
        else:
            u = (t - 6.5) / 3.5
            eye = (0.2 - u * 1.35, -b + 0.55 + u * 1.6, 1.83 + u * 0.14)
            aim = (0, 1.3, 2.16)
            lens = 17
            light = (-1, 0.76 - 0.54 * u, -0.53)
        scene.camera.location = eye
        scene.camera.data.lens = lens
        look(scene.camera, Vector(aim) - Vector(eye))
        look(sun, light)
        for name, door in data["doors"].items():
            obj = scene.objects[name]
            obj.rotation_mode = "XYZ"
            obj.rotation_euler.z = radians(door["degrees"]) * ease((t - 3.78) / 2)
        scene.view_settings.exposure = 3.55 if t >= 6.5 else 0
        scene.render.filepath = str(dest)
        bpy.ops.render.render(write_still=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frames / "%04d.png"),
            "-frames:v",
            str(10 * fps),
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(directory / "review.mp4"),
        ],
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--fps", type=int, default=24)
    film(**vars(p.parse_args()))
