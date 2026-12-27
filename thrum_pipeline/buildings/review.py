"""Reopen the portable package in a clean Blender scene and photograph it."""

import argparse
import json
from pathlib import Path
from math import radians

import bpy
from mathutils import Vector


def look(obj, direction):
    obj.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()


def setup(width, samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 5
    sc.cycles.transparent_max_bounces = 8
    sc.render.resolution_x = width
    sc.render.resolution_y = round(width * 2 / 3)
    sc.render.resolution_percentage = 100
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 6
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.world = bpy.data.worlds.new("Sky")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.58, 0.73, 1, 1)
    bg.inputs[1].default_value = 0.86
    bpy.ops.mesh.primitive_plane_add(size=500, location=(0, 0, -0.002))
    ground = bpy.data.materials.new("Ground")
    ground.use_nodes = True
    ground.node_tree.nodes["Principled BSDF"].inputs[0].default_value = (
        0.52,
        0.49,
        0.43,
        1,
    )
    bpy.context.object.data.materials.append(ground)
    bpy.ops.object.light_add(type="SUN", location=(10, -6, 9))
    sun = bpy.context.object
    sun.data.energy = 5.2
    sun.data.angle = radians(4)
    sun.data.color = (1, 0.81, 0.62)
    bpy.ops.object.camera_add()
    sc.camera = bpy.context.object
    sc.camera.data.clip_start = 0.025
    return sc, sun


def shots(s):
    a, b, e = s["width"] / 2, s["depth"] / 2, s["eaves"]
    d = max(a * 1.6, b, e + s["rise"])
    door = next(o for o in s["walls"]["front"] if o["kind"] == "door")
    center = door["center"]
    distance = max(4.9, door["height"] * 1.72, door["width"] * 1.72)
    return {
        "street": ((d * 2.35, -d * 3.35, 4.7), (0, -0.64, 2.81), 50),
        "rear": ((-d * 2.5, d * 3.1, 8.2), (0, 0.2, 2.87), 49),
        "inside": ((0.23, -b + 0.65, 1.94), (0, b, 2.45), 18),
        "window": ((a + 3.1, -b + 0.4, 2.06), (a, -b * 0.69, 2.27), 34),
        "entry": (
            (center - 1.42, -b - distance, 1.55),
            (center, -b, door["sill"] + door["height"] * 0.6),
            30,
        ),
        "desk": ((1.86, -2.06, 2.18), (-0.2, 0.04, 1.22), 35),
        "roof": (
            (a + 2, b + 1.6, e + s["rise"] + 2.9),
            (0, b - 0.55, e + s["rise"]),
            51,
        ),
        "loft": ((-1.4, -b + 1.5, 2.92), (0.5, 0, 4.3), 25),
        "cut": ((d * 1.6, -d * 2, 2.6 * d), (0, 0, 2.1), 34),
    }


def render(directory, views, width=960, samples=6):
    directory = directory.resolve()
    data = json.loads((directory / "building.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(directory / "building.glb"))
    sc, sun = setup(width, samples)
    for view in views:
        pos, target, lens = shots(data["design"])[view]
        sc.camera.location = pos
        sc.camera.data.lens = lens
        look(sc.camera, Vector(target) - Vector(pos))
        look(sun, (1, -0.7, -0.85) if view == "rear" else (-1, 0.59, -0.76))
        for obj in sc.objects:
            if obj.name.startswith(("Roof.", "Structure.Rafters", "Structure.Truss")):
                obj.hide_render = view == "cut"
        for name, info in data["doors"].items():
            bpy.data.objects[name].rotation_mode = "XYZ"
            bpy.data.objects[name].rotation_euler.z = radians(
                info["degrees"] if view in ("entry", "cut", "inside", "desk") else 0
            )
        sc.view_settings.exposure = 3.85 if view in ("inside", "loft", "desk") else 0
        sc.render.filepath = str(directory / f"{view}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("views", nargs="+")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--samples", type=int, default=6)
    render(**vars(p.parse_args()))
