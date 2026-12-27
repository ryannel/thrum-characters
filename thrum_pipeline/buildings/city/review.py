"""Reopen a compiled street or house in Blender for stills and section views."""

import argparse
from pathlib import Path
from math import radians
import json

import bpy
from mathutils import Vector
from ..review import look, setup


def shots(data):
    if "cells" in data:
        mid = data["length"] * 0.5
        cell = next(
            c["x"]
            for c in data["cells"]
            if c["pair"] == (data.get("focus") or 0) and not c["opposite"]
        )
        end = next(
            c["x"]
            for c in data["cells"]
            if c["pair"] == (data.get("focus") or 0) and c["opposite"]
        )
        span = end - cell
        return {
            "promenade": (
                (cell + 0.29 * span, -12.86, 1.79),
                (cell + 0.44 * span, 0, 1.79),
                28,
                1.96,
                0.122,
            ),
            "shopkeepers": (
                (cell + 0.522 * span, -6.644, 1.71),
                (cell + 0.63 * span, 0.2, 1.71),
                26,
                1.85,
                0.137,
            ),
            "square": (
                (end + 4.57, -13.962, 7.44),
                (end - 13.146, -1.252, 4.78),
                24,
                1.99,
                0.038,
            ),
            "avenue": (
                (cell - 0.35, -11, 2.1),
                (cell + 28, -10.7, 2.1),
                24,
                2.06,
                0.104,
            ),
            "kerb": (
                (cell + 1.93, -3.28, 1.71),
                (cell + 21, -2.05, 1.71),
                19,
                1.96,
                0.122,
            ),
            "turn": (
                (end + 4.35, -14.28, 2.26),
                (end - 16, -1.64, 2.26),
                27,
                1.94,
                0.127,
            ),
            "roofline": (
                (cell - 16.5, -21, 23.1),
                (cell + 32, -7.5, 6.45),
                34,
                1.91,
                0,
            ),
            "district": (
                (mid - 41, -164, 238),
                (mid, -11, 3),
                -data["length"] * 1.116,
                2.53,
                0,
            ),
        }
    if "length" in data:
        mid = data["length"] * 0.5
        extent = max(19.2, mid * 2.15)
        return {
            "row": ((mid, -68, 8.262), (mid, 0, 8.262), -extent, extent / 19.2, 0),
            "view": (
                (mid * 2.62, -mid * 1.36, 2.32),
                (mid * 1.20, 0, 2.32),
                28,
                2.15,
                0.106,
            ),
            "pub": ((mid * 0.38, -15.95, 1.77), (mid * 0.49, 0, 1.77), 29, 1.39, 0.186),
            "lane": ((mid * 1.08, -5.7, 1.58), (mid * 1.56, 0, 1.58), 24, 1.85, 0.135),
            "windows": (
                (mid * 1.31, -8.65, 4.65),
                (mid * 1.39, 0, 5.63),
                31,
                1.58,
                0.025,
            ),
            "timber": ((mid * 0.25, -4.9, 1.7), (mid * 0.92, 0, 1.7), 19, 1.87, 0.153),
            "corner": ((49, -5.64, 2.27), (40.1, 1.37, 2.27), 26, 1.61, 0.086),
            "walk": ((33, -7.2, 1.76), (18, 0, 1.76), 27, 1.9, 0.154),
            "station": (
                (mid * 1.078, -5.546, 1.485),
                (mid * 1.071, 0, 1.485),
                30,
                1.62,
                0.092,
            ),
            "cycle": ((34.46, -5.64, 1.22), (32.644, -2.628, 0.73), 36, 1.66, 0.0),
            "traffic": ((1.38, -8.7, 1.822), (34.11, -7.0, 1.822), 28, 2.1, 0.053),
            "editLeft": (
                (mid * 0.886, -5.446, 1.656),
                (mid * 1.103, 0.1, 1.656),
                28,
                1.66,
                0.094,
            ),
            "editRight": (
                (mid * 1.267, -5.371, 1.747),
                (mid * 1.122, 0.05, 1.747),
                28,
                1.66,
                0.081,
            ),
            "edit": (
                (mid * 1.03, -9.41, 1.81),
                (mid * 1.155, 0.0, 1.81),
                31,
                1.82,
                0.153,
            ),
            "shops": ((12.6, -8.25, 1.72), (16.75, 0, 1.72), 28, 1.91, 0.094),
            "above": ((1, -32, 23), (19, 3, 7), 32, 1.88, 0),
            "alley": ((48, 27, 17), (25, 9, 7), 29, 1.78, 0),
        }
    w = data["design"]["width"]
    d = data["design"].get("depth", 11.8)
    u = data["levels"][1]
    z = data["levels"][2]
    top = data["levels"][-1]
    wing = data["design"].get("wing", 3.9)
    mid = (d + wing) * 0.5
    aisle = (w - 2.46) * 0.5
    return {
        "trade": (
            (aisle - 0.32, 1.04, 1.58),
            (aisle + 0.04, 6.17, 1.54),
            20,
            1.62,
            0.022,
        ),
        "bar": ((0.856, 2.214, 1.643), (w - 3.27, 5.922, 1.38), 23, 1.68, 0.016),
        "seat": ((w - 3.036, 7.782, 1.54), (1.205, 3.54, 1.296), 22, 1.66, 0.018),
        "station": ((w - 3.216, 2.591, 1.523), (0.857, 5.651, 1.413), 21, 1.66, 0.03),
        "display": ((2.411, 7.895, 1.221), (0.65, 5.428, 1.248), 25, 1.76, 0.022),
        "work": (
            (w * 0.362, d + 0.477, 1.61),
            (0.665, d + wing * 0.618, 1.261),
            19,
            1.62,
            0.026,
        ),
        "lobby": ((w * 0.48, 1.27, 1.678), (w - 0.985, 2.255, 1.532), 21, 1.66, 0.052),
        "front": ((w + 5, -20, 3.8), (w * 0.5, 0, 3.8), 32, 0.94, 0.17),
        "back": ((w + 11, 26, 12), (w * 0.48, 9, 7), 28, 1, 0),
        "shop": ((0.91, 0.81, 1.69), (2.65, 5.6, 1.55), 18, 1.55, 0.026),
        "counter": ((3.86, 7.9, 1.65), (2.17, 2, 1.62), 20, 1.55, 0.033),
        "stair": ((w - 1.6, 2.65, 1.65), (w - 1.41, 6.1, 2.41), 17, 1.3, 0),
        "landing": ((w - 1.84, 3.47, u + 1.43), (w - 1.5, 6.1, u + 1.77), 14, 1.3, 0),
        "sitting": ((4.8, 0.72, u + 1.43), (1.786, 2.13, u + 1.14), 20, 1.6, 0),
        "bed": ((4.665, 0.745, z + 1.48), (1.42, 1.904, z + 0.91), 21, 1.6, 0),
        "kitchen": (
            (w * 0.46, d + 0.41, u + 1.54),
            (0.71, d + 2.18, u + 1.06),
            20,
            1.54,
            0,
        ),
        "music": ((2.78, 3.46, u + 1.45), (1.43, 5.11, u + 1.0), 19, 1.52, 0.015),
        "studio": ((4.86, 0.651, top + 1.42), (1.485, 2.025, top + 1.07), 22, 1.6, 0),
        "slice": ((w + 17, -7, 15), (w * 0.5, 7.7, 6.4), -23, 1.16, 0),
        **{
            f"plan{i}": (
                (w * 0.5, mid, 37),
                (w * 0.5, mid, 0),
                -(2 * mid + 1.35),
                0.58,
                0,
            )
            for i in range(len(data["levels"]))
        },
        **{
            f"floor{i}": (
                (w + 10, -5, floor + 21),
                (w * 0.5, mid, floor + 0.7),
                -18.7,
                1.16,
                0,
            )
            for i, floor in enumerate(data["levels"])
        },
    }


def frame_section(camera, objects, aspect):
    """Keep tall sections and irregular returns inside the orthographic frame."""
    bpy.context.view_layer.update()
    view = camera.matrix_world.inverted()
    points = [
        view @ obj.matrix_world @ Vector(vertex)
        for obj in objects
        if obj.type == "MESH" and not obj.hide_render
        for vertex in obj.bound_box
    ]
    x, y, _ = zip(*points)
    centre = Vector(((min(x) + max(x)) / 2, (min(y) + max(y)) / 2, 0))
    camera.location += camera.matrix_world.to_3x3() @ centre
    camera.data.ortho_scale = 1.105 * max(max(x) - min(x), (max(y) - min(y)) * aspect)


def render(glb, views, width=1220, samples=6, out=None):
    glb = glb.resolve()
    data = json.loads(glb.with_suffix(".json").read_text())
    out = (out or glb.parent).resolve()
    out.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    objects = list(bpy.context.scene.objects)
    sc, sun = setup(width, samples)
    ground = next(o for o in sc.objects if o.name == "Plane")
    ground.location.z = -0.16 if "length" in data else -0.002
    if "cells" in data:
        ground.scale = (3.0, 3.0, 1.0)
        tree = sc.world.node_tree
        normal = tree.nodes.new("ShaderNodeTexCoord")
        separate = tree.nodes.new("ShaderNodeSeparateXYZ")
        tree.links.new(normal.outputs["Generated"], separate.inputs[0])
        ramp = tree.nodes.new("ShaderNodeValToRGB")
        tree.links.new(separate.outputs[2], ramp.inputs[0])
        ramp.color_ramp.elements[0].color = (0.905, 0.865, 0.715, 1)
        ramp.color_ramp.elements[1].position = 0.52
        ramp.color_ramp.elements[1].color = (0.164, 0.42, 0.80, 1)
        tree.links.new(ramp.outputs[0], tree.nodes["Background"].inputs[0])
        sc.camera.data.clip_end = 1600
        sc.render.film_transparent = False
    lamps = []
    display = []
    for lot in data.get("lots", []):
        f = glb.parent / lot["path"] / "building.json"
        if f.exists():
            for record in json.loads(f.read_text())["lights"]:
                if record["position"][1] < 0.9:
                    record["position"][0] += lot["offset"]
                    display.append(record)
    for info in data.get("lights", []) + display:
        bpy.ops.object.light_add(type="POINT", location=info["position"])
        lamp = bpy.context.object
        lamp.data.energy = info["energy"]
        lamp.data.shadow_soft_size = info["soft"]
        lamp.data.color = (1, 0.72, 0.44)
        lamps.append(lamp)
    for view in views:
        pos, target, lens, aspect, shift = shots(data)[view]
        sc.render.resolution_y = round(width / aspect)
        cam = sc.camera
        cam.location = pos
        cam.data.sensor_fit = "HORIZONTAL"
        cam.data.type = "ORTHO" if lens < 0 else "PERSP"
        cam.data.ortho_scale = abs(lens) * (aspect if view.startswith("plan") else 1)
        cam.data.lens = abs(lens)
        cam.data.shift_y = shift
        look(cam, Vector(target) - Vector(pos))
        look(
            sun,
            (-0.84, -0.88, -1.0)
            if view in ("alley", "back", "slice")
            else (-0.75, 1.0, -0.88),
        )
        if "cells" in data:
            look(
                sun,
                (0.89, 0.44, -0.89)
                if view not in ("kerb", "turn", "promenade", "shopkeepers", "square")
                else (-0.71, 0.57, -0.77),
            )
            sun.data.energy = 4.5
        inside = view in (
            "trade",
            "bar",
            "seat",
            "display",
            "station",
            "work",
            "lobby",
            "shop",
            "counter",
            "stair",
            "landing",
            "sitting",
            "bed",
            "kitchen",
            "music",
            "studio",
        )
        sc.view_settings.exposure = 1.2 if inside else -0.18
        for lamp in lamps:
            lamp.hide_render = not (inside or display)
        if view == "counter":
            sc.view_settings.exposure = 0.68
        for obj in objects:
            obj.hide_render = False
            if view.startswith(("floor", "plan")):
                obj.hide_render = obj.name.split(".")[
                    1
                ] != f"F{view[-1]}" or obj.name.endswith((".Lamps", ".Sconce"))
                if view.startswith("floor") and obj.name.endswith(
                    (".Parties", ".LiningSides")
                ):
                    obj.hide_render = True
            if view == "slice":
                obj.hide_render = any(
                    n in obj.name
                    for n in (
                        ".Roof.",
                        ".Parties",
                        ".LiningSides",
                        ".F" + str(len(data["levels"]) - 1) + ".Lamps",
                    )
                )
            if obj.name in data.get("doors", {}):
                obj.rotation_mode = "XYZ"
                obj.rotation_euler.z = radians(
                    data["doors"][obj.name]["degrees"]
                    if view.startswith(("floor", "plan"))
                    else 0
                )
        if view == "slice" or view.startswith(("floor", "plan")):
            frame_section(cam, objects, width / sc.render.resolution_y)
        if view.startswith(("floor", "plan")):
            sc.view_settings.exposure = -0.08
        sc.render.filepath = str(out / f"{view}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("glb", type=Path)
    p.add_argument("views", nargs="+")
    p.add_argument("--width", type=int, default=1220)
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--out", type=Path)
    render(**vars(p.parse_args()))
