"""Frame the exported quay from the water, the pavement and roof level."""

import argparse
from pathlib import Path
import bpy
from mathutils import Vector
from ...review import look, setup
from ..addresses import read
from ....receipts import sha256_file


def cameras(length, top=20.0):
    m = length * 0.5
    z = 0.5 * (top - 1.4)
    span = max(0.55 * (top + 2.8), length * 1.065)
    aspect = min(3.54, span / (top + 3.2))
    return dict(
        iron=((m - 12.5, -8.4, 1.71), (m + 0.47, 0, 3.15), 27, 1.79, 0.077),
        fanlight=((m - 9.78, -5.24, 1.82), (m - 9.391, 0, 1.91), 40, 1.34, 0.028),
        parapet=((m + 5, -6.11, 18.86), (m - 5.73, 2.4, 15.95), 38, 1.79, 0.034),
        crescent=((m + 12.17, -32.8, 2.711), (m, 0, 3.24), 30, 1.75, 0.136),
        plate=((m, -110, 11.5), (m, 0, 11.5), -length, length / 23, 0),
        elevation=((m, -110, z), (m, 0, z), -span, aspect, 0),
        opposite=((m, -0.86 * length, 3.1), (m, 0, 3.1), 29, 3.02, 0.068),
        water=((m - 15, -31.5, 1.66), (m + 2.7, 0, 2.4), 25, 2.24, 0.098),
        landing=((m + 12.9, -28.3, 1.54), (m - 6.21, 0, 2.16), 25, 2.25, 0.094),
        cafes=((m - 16.5, -8.07, 1.69), (m - 1.6, -2.61, 2.61), 25, 2.03, 0.095),
        gable=((m - 3.85, -19.7, 3.3), (m + 0.7, 0, 4.52), 29, 1.69, 0.13),
        sash=((m - 8.5, -7.21, 6.35), (m - 1.61, 0, 6.49), 49, 1.77, 0.018),
        doors=((m + 0.94, -7.88, 1.7), (m + 6.6, 0, 1.94), 38, 1.77, 0.06),
        slates=((m + 2, -9.43, 20.36), (m + 13.8, 2.61, 14.4), 33, 1.895, 0.0),
        roof=((m - 21.91, -32.78, 37.18), (m + 2, 1.14, 8.98), 26, 1.99, 0),
        east=((m + 30.19, -8.57, 2.18), (m + 10, -2.47, 2.86), 26, 2.03, 0.096),
        boom=((m - 23.54, -20.3, 2.16), (m + 1.23, -4.21, 1.92), 32, 2.08, 0.091),
        cut=((m + 6, -9.57, 1.65), (m - 7, -3.19, 2.4), 31, 1.94, 0.114),
        reflections=((m - 14.68, -33.16, 1.21), (m + 2.9, 0, 2.1), 29, 2.27, 0.048),
        front=((m - 10.07, -31.44, 2.86), (m + 3.1, 0, 3.98), 24, 2.19, 0.084),
        winch=((m + 12.21, -33.39, 1.15), (m - 0.67, 0, 3.74), 28, 2.23, 0.019),
        passage=((m + 6.85, -5.7, 1.57), (m - 6.46, -2.36, 1.77), 29, 2.06, 0.105),
        arch=((m - 3.85, -19.7, 3.3), (m + 0.7, 0, 4.52), 29, 1.69, 0.13),
        blue=((m - 15, -31.5, 1.66), (m + 2.7, 0, 2.4), 25, 2.24, 0.098),
        evening=((m + 12.9, -28.3, 1.54), (m - 6.21, 0, 2.16), 25, 2.25, 0.076),
        lights=((m - 16.5, -8.07, 1.69), (m - 1.6, -2.61, 2.61), 25, 2.03, 0.095),
        twilight=((m + 20, -30.8, 1.2), (m - 1.3, 0, 2.6), 28, 2.13, 0.098),
        axon=(
            (m + length * 0.41, -length * 0.745, 52),
            (m, -3, 6),
            -length * 1.16,
            1.9,
            0,
        ),
    )


def lamps(scene, manifest, directory):
    fixtures = []
    for lot in manifest.get("lots", []):
        source = directory / lot["path"] / "building.json"
        if not source.exists():
            continue
        info = read(source)
        if info["glb_sha256"] != lot["glb_sha256"]:
            raise ValueError("Check fixture positions against the model")
        for record in info["lights"]:
            x, y, z = record["position"]
            light = bpy.data.lights.new("Night", type="POINT")
            lamp = bpy.data.objects.new("Lamp", light)
            scene.collection.objects.link(lamp)
            lamp.location = (x + lot["offset"], y, z)
            light.shadow_soft_size = record["soft"]
            light.color = (1, 0.492, 0.218) if y < 0 else (1, 0.575, 0.286)
            light.energy = record["energy"]
            fixtures.append(lamp)
    return fixtures


def glow(on):
    for name, power, color in [
        ("LanternScreen", 4.0, (1, 0.594, 0.238)),
        ("Light", 6.4, (1, 0.56, 0.27)),
        ("RoomHoney", 1.82, (1, 0.545, 0.23)),
        ("RoomAmber", 1.41, (1, 0.418, 0.161)),
        ("ShopInterior", 0.435, (1, 0.376, 0.129)),
    ]:
        mat = bpy.data.materials.get(name)
        if not mat:
            continue
        bs = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bs:
            continue
        bs.inputs["Emission Color"].default_value = (*color, 1)
        bs.inputs["Emission Strength"].default_value = (
            power if on else (0.87 if name == "Light" else 0)
        )


def render(path, views, width=1440, samples=6, out=None):
    f = read(path.with_suffix(".json"))
    if f["glb_sha256"] != sha256_file(path):
        raise ValueError("Check export digest")
    dest = (out or path.parent).resolve()
    dest.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    scene = bpy.context.scene
    count = sum(len(o.data.loop_triangles) for o in scene.objects if o.type == "MESH")
    if count != f["triangles"]:
        raise ValueError("Different triangle count after import")
    top = max(
        (o.matrix_world @ Vector(v)).z
        for o in scene.objects
        if o.type == "MESH"
        for v in o.bound_box
    )
    sc, sun = setup(width, samples)
    ground = next(o for o in sc.objects if o.name == "Plane")
    ground.location.z = -2.85 if f.get("quay") else -0.157
    cam = sc.camera
    cam.data.clip_end = 1600
    tree = sc.world.node_tree
    tex = tree.nodes.new("ShaderNodeTexCoord")
    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    tree.links.new(tex.outputs["Generated"], split.inputs[0])
    tree.links.new(split.outputs[2], ramp.inputs[0])
    tree.links.new(ramp.outputs[0], tree.nodes["Background"].inputs[0])
    ramp.color_ramp.elements[1].position = 0.52
    points = (
        lamps(sc, f, path.parent)
        if f.get("family") == "harbour" and path.stem != "far"
        else []
    )
    for view in views:
        dusk = view in (
            "twilight",
            "blue",
            "evening",
            "lights",
            "reflections",
            "winch",
            "arch",
            "passage",
        )
        for o in points:
            o.hide_render = not dusk
        glow(dusk)
        eye, target, lens, aspect, shift = cameras(f["length"], top)[view]
        sc.render.resolution_y = round(width / aspect)
        cam.location = eye
        cam.data.type = "ORTHO" if lens < 0 else "PERSP"
        cam.data.sensor_fit = "HORIZONTAL"
        cam.data.ortho_scale = abs(lens)
        cam.data.lens = abs(lens)
        cam.data.shift_y = shift
        look(cam, Vector(target) - Vector(eye))
        look(
            sun,
            (0.77, 1, -1.03)
            if view not in ("east", "landing", "roof", "cut")
            else (-1, 0.7, -0.82),
        )
        sun.data.energy = 0.39 if dusk else 4.68
        sun.data.color = (1, 0.766, 0.52) if dusk else (1, 0.855, 0.672)
        tree.nodes["Background"].inputs[1].default_value = 0.345 if dusk else 0.91
        ramp.color_ramp.elements[0].color = (
            (0.47, 0.61, 0.91, 1) if dusk else (0.903, 0.934, 0.959, 1)
        )
        ramp.color_ramp.elements[1].color = (
            (0.025, 0.091, 0.279, 1) if dusk else (0.159, 0.44, 0.868, 1)
        )
        sc.view_settings.exposure = 1.07 if dusk else 0.0
        sc.render.filepath = str(dest / (view + ".png"))
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("views", nargs="+")
    p.add_argument("--width", type=int, default=1440)
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--out", type=Path)
    render(**vars(p.parse_args()))
