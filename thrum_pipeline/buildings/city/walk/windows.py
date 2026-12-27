"""Compare through-glass views of reloaded terrace exports at the same camera pose."""

import argparse
from pathlib import Path
from math import radians
import bpy
from mathutils import Vector

from ...review import look, setup
from ..addresses import read
from ....receipts import atomic_write_json, sha256_file


def shots(house):
    w = house["design"]["width"]
    x, z, span, h = house["design"]["floors"][0][0]
    ht = z + 0.504 * h
    return {
        "outside": ((w * 0.38, -4.41, 1.653), (w * 0.44, 2.4, 1.802), 21),
        "front": ((w * 0.59, -2.163, 1.643), (w * 0.423, 3.54, 1.555), 26),
        "glass": ((w * 0.358, -0.782, 1.667), (w * 0.276, 3.8, 1.56), 23),
        "along": ((-0.821, -2.111, 1.662), (w * 0.527, 0.981, 1.514), 28),
        "casement": ((x + 0.221, -1.067, ht + 0.097), (x + 0.063, 2.5, ht - 0.69), 30),
        "threshold": ((w * 0.21, -0.884, 1.623), (w * 0.388, 3.212, 1.565), 21),
        "inside": ((w * 0.22, 1.54, 1.668), (w * 0.412, 6.45, 1.41), 23),
        "upper": ((x - 1.42, -6.719, ht - 0.046), (x + 0.29, 1.618, ht - 0.344), 46),
        "return": ((w * 0.333, 3.955, 1.687), (w * 0.46, -0.89, 1.515), 22),
        "light": ((w * 0.73, -1.283, 1.624), (w * 0.53, 5.188, 1.476), 31),
        "street": ((-0.62, -4.31, 1.627), (w * 1.1, 0.514, 2.17), 28),
    }


def render(glb, out, views, width=1280, samples=8, daylight=False):
    data = read(glb.with_suffix(".json"))
    if data["glb_sha256"] != sha256_file(glb):
        raise ValueError("Check street export")
    houses = {}
    for lot in data["lots"]:
        if lot["mode"] == "public":
            continue
        info = read(glb.parent / lot["path"] / "building.json")
        if info["glb_sha256"] != lot["glb_sha256"]:
            raise ValueError("Stale lamp placement")
        houses[lot["id"]] = (lot["offset"], info)
    out.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb.resolve()))
    sc, sun = setup(width, samples)
    sc.render.resolution_y = round(width * 0.625)
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = (
        0.79 if daylight else 0.146
    )
    sun.data.energy = 4.61 if daylight else 0.124
    sun.data.angle = radians(7)
    look(sun, (-0.65, 0.42, -0.526))
    sc.view_settings.exposure = 0.56 if daylight else 1.46
    next(o for o in sc.objects if o.name == "Plane").location.z = -0.16
    for offset, house in houses.values():
        for info in house["lights"]:
            x, y, z = info["position"]
            src = bpy.data.lights.new("Installed", type="POINT")
            src.energy = info["energy"] * 1.64
            src.shadow_soft_size = info["soft"]
            src.color = (1, 0.69, 0.38)
            obj = bpy.data.objects.new("Practical", src)
            sc.collection.objects.link(obj)
            obj.location = x + offset, y, z
    for view in views:
        key, tag = view.split("-")
        offset, house = houses[key]
        pos, aim, lens = shots(house)[tag]
        sc.camera.location = Vector(pos) + Vector((offset, 0, 0))
        sc.camera.data.lens = lens
        look(sc.camera, Vector(aim) - Vector(pos))
        sc.render.filepath = str((out / (view + ".png")).resolve())
        bpy.ops.render.render(write_still=True)
        atomic_write_json(
            out / (view + ".json"),
            dict(
                lot=key,
                tag=tag,
                glb_sha256=data["glb_sha256"],
                mode=house["mode"],
                daylight=daylight,
                position_m=pos,
                aim_m=aim,
                offset_m=offset,
                lens_mm=lens,
                samples=samples,
                png_sha256=sha256_file(out / (view + ".png")),
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("glb", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("views", nargs="+")
    cli.add_argument("--width", type=int, default=1280)
    cli.add_argument("--samples", type=int, default=8)
    cli.add_argument("--daylight", action="store_true")
    render(**vars(cli.parse_args()))
