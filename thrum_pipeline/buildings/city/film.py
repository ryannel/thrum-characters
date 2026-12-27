"""Film the reloaded district, retail entrance, stairs and an isolated shop-house cutaway."""

import argparse
import json
from pathlib import Path
from math import radians, cos, sin
import subprocess
import bpy
from mathutils import Vector
from ...receipts import atomic_write_json, sha256_file
from ..review import look, setup
from .traverse import samples
from .compile import fingerprint

CUTS = (
    ("avenue", 4),
    ("front", 3),
    ("books", 4),
    ("stairs", 4),
    ("kitchen", 3),
    ("section", 5),
)


def ease(t):
    x = max(0, min(1, t))
    return x * x * (3 - 2 * x)


def film(avenue, row, out, width=1024, samples_per_pixel=5, fps=24, preview=False):
    if width < 256 or width % 2 or fps < 1 or samples_per_pixel < 1:
        raise ValueError("Check film dimensions, frame rate and samples")
    avenue, row, out = avenue.resolve(), row.resolve(), out.resolve()
    district = json.loads((avenue / "district.json").read_text())
    street = json.loads((row / "street.json").read_text())
    lot = next(c for c in street["lots"] if c["mode"] == "full")
    unit = (row / lot["path"] / "building.json").resolve()
    data = json.loads(unit.read_text())
    w = data["design"]["width"]
    x = lot["offset"]
    u = data["levels"][1]
    d = data["design"]["depth"]
    inputs = [
        (avenue / "district.glb", district),
        (row / "street.glb", street),
        (unit.with_suffix(".glb"), data),
    ]
    for source, meta in inputs:
        if sha256_file(source) != meta["glb_sha256"]:
            raise ValueError(f"{source} differs from its manifest")
    if lot["glb_sha256"] != data["glb_sha256"]:
        raise ValueError("House and street exports disagree")
    pose = samples(unit, 4000)
    config = dict(
        sha=[m["glb_sha256"] for _, m in inputs],
        script=sha256_file(Path(__file__)),
        route=fingerprint(pose.tolist()),
        cuts=CUTS,
        width=width,
        samples=samples_per_pixel,
        fps=fps,
    )
    frames = out / ("preview" if preview else "frames-" + fingerprint(config)[:14])
    frames.mkdir(exist_ok=True, parents=True)
    atomic_write_json(frames / "film.json", config)
    last = None
    index = 0
    for shot, duration in CUTS:
        group = {"avenue": 0, "front": 1, "books": 1}.get(shot, 2)
        if group != last:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=str(inputs[group][0]))
            scene = bpy.context.scene
            objects = list(scene.objects)
            scene, sun = setup(width, samples_per_pixel)
            scene.render.use_persistent_data = True
            scene.render.threads = 5
            scene.render.resolution_y = round(width * 9 / 32) * 2
            scene.render.image_settings.file_format = "PNG"
            scene.render.image_settings.color_mode = "RGB"
            scene.render.image_settings.compression = 11
            ground = scene.objects["Plane"]
            ground.location.z = -0.16 if group < 2 else -0.003
            ground.scale = (3, 3, 1)
            if group in (1, 2):
                for lamp in data["lights"]:
                    point = Vector(lamp["position"])
                    if group == 1:
                        point.x += x
                    bpy.ops.object.light_add(type="POINT", location=point)
                    light = bpy.context.object.data
                    light.energy = lamp["energy"]
                    light.color = (1, 0.72, 0.44)
                    light.shadow_soft_size = lamp["soft"]
            last = group
        camera = scene.camera
        camera.data.type = "ORTHO" if shot == "section" else "PERSP"
        camera.data.ortho_scale = 33.2
        camera.data.clip_end = 1600
        camera.data.sensor_fit = "HORIZONTAL"
        for obj in objects:
            obj.hide_render = shot == "section" and any(
                n in obj.name
                for n in (
                    ".Roof.",
                    ".Parties",
                    ".LiningSides",
                    f".F{len(data['levels']) - 1}.Lamps",
                )
            )
        count = fps * duration
        for j in [0, count // 2, count - 1] if preview else range(count):
            dest = frames / (f"{shot}-{j:03}.png" if preview else f"{index:05}.png")
            index += 1
            if not preview and dest.is_file() and dest.stat().st_size > 10000:
                continue
            t = j / (count - 1)
            azimuth = (-0.97, 1, -1.03)
            shift = 0
            exposure = -0.06
            opening = 0
            if shot == "avenue":
                origin = district["focus"] * 55
                eye = (origin + 3.1 + t * 10.4, -12.1, 8.35 - t * 5.61)
                target = (origin + 24 + t * 6.24, -1.31, 5.63 - t * 1.52)
                lens = 24
                azimuth = (-1.19 + t * 1.651, 0.74, -0.83)
            elif shot == "front":
                eye = (x + 0.80 + t * 4.93, -10.21 + t * 3.65, 1.78)
                target = (x + w * 0.43, 0, 1.78)
                shift = 0.124
                lens = 26
            elif shot == "books":
                opening = ease(t * 2.35)
                eye = (x + 1.03 + 0.132 * t, -1.55 + t * 3.272, 1.655)
                target = (x + 1.04 + 1.921 * ease(t), 4.661, 1.553)
                exposure = 0.195 + 1.035 * ease((t - 0.18) * 2.12)
                lens = 19
            elif shot == "stairs":
                eye, target = pose[round((0.097 + 0.111 * t) * 4000)]
                opening = 1
                lens = 16
                exposure = 1.28
            elif shot == "kitchen":
                eye = (w * 0.48 + 0.26 * t, d + 0.384 + 1.318 * t, u + 1.57)
                target = (0.704, d + 2.335 + 0.111 * t, u + 1.139)
                lens = 19
                exposure = 1.13
            else:
                theta = radians(-53 + 62 * t)
                eye = (w / 2 + 25 * cos(theta), 7.56 + 25 * sin(theta), 13.1 + 3.15 * t)
                target = (w / 2, 7.56, data["height"] * 0.468)
                lens = 33
                azimuth = (-0.922, -0.92 + 1.56 * t, -1.04)
                opening = ease(t * 1.87)
            if group:
                for name, door in data["doors"].items():
                    obj = scene.objects[name]
                    obj.rotation_mode = "XYZ"
                    obj.rotation_euler.z = radians(door["degrees"]) * opening
            camera.location = eye
            camera.data.shift_y = shift
            camera.data.lens = lens
            look(camera, Vector(target) - Vector(eye))
            look(sun, azimuth)
            scene.view_settings.exposure = exposure
            scene.render.filepath = str(dest)
            bpy.ops.render.render(write_still=True)
    if not preview:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(frames / "%05d.png"),
                "-frames:v",
                str(index),
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / "street.mp4"),
            ],
            check=True,
        )
        atomic_write_json(
            out / "street.json",
            {**config, "frames": index, "sha256": sha256_file(out / "street.mp4")},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("avenue", "row", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--samples", dest="samples_per_pixel", type=int, default=5)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--preview", action="store_true")
    film(**vars(p.parse_args()))
