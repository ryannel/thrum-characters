"""Render a reimported square at eye, corner and neighbourhood scale."""

import argparse
import math
from pathlib import Path
import bpy
from mathutils import Vector
from ..review import look, setup
from .addresses import read
from ...receipts import sha256_file


def viewpoints(info):
    c = info["focus"][0]
    q = (info.get("span_m", 44) - 44) * 0.5

    def p(x, z, h):
        return (x + c, -c - z, h)

    h = info["span_m"]
    return dict(
        town=((q - 0.49 * h, -q - 0.66 * h, 0.61 * h), (q, -q, 0), -1.48 * h, 1.56, 0),
        plan=((q, -q, 2 * h), (q, -q, 0), -1.045 * h, 1, 0),
        hub=(p(-38, -51, 44), p(4, 4, 0), 38, 1.71, 0.064),
        crossing=(p(-7.3, 1.45, 3.8), p(23, 14, 4.61), 29, 1.99, 0.049),
        lantern=(p(-6.86, 7.53, 1.64), p(22.0, 19.5, 2.4), 25, 2.09, 0.112),
        right=(p(25, 2.55, 1.70), p(10, 11.8, 2.76), 27, 1.92, 0.109),
        garden=(p(11.45, -11, 53), p(39, -45, 0), 31, 1.64, 0.06),
        court=(p(-53, -52, 1.71), p(-22, -29, 3.98), 27, 1.99, 0.092),
        service=(p(-41, -32, 1.71), p(-22, -45, 4.42), 28, 1.89, 0.103),
        approach=(p(-28, -20, 2.1), p(-8, 2, 2.21), 27, 1.89, 0.106),
        survey=(p(109, -99, 92), p(27, 36, 0), 37, 1.87, 0.036),
        pavilion=(p(-46, -30.97, 1.67), p(-42, -42, 2.23), 32, 1.94, 0.035),
        greenhouse=(p(37.72, -30.54, 1.75), p(42, -42, 2.036), 30, 1.85, 0.039),
        fountain=(p(-46.1, 52.4, 1.71), p(-42, 42, 1.89), 28, 1.96, 0.053),
        roof=(p(-38, -13, 36), p(-42, -42, 2.3), 35, 1.65, 0.057),
        avenue=(p(-6.72, -0.8, 1.72), p(56, 1.9, 1.91), 32, 2.17, 0.102),
        down=(p(16, 3, 7.38), p(75, 10, 5.25), 37, 2.0, -0.008),
        turn=(p(-14.18, 7.3, 1.72), p(27, 8.4, 2.038), 30, 2.04, 0.107),
    )


def sky(sc):
    tree = sc.world.node_tree
    normal = tree.nodes.new("ShaderNodeTexCoord")
    separate = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(normal.outputs["Generated"], separate.inputs[0])
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    tree.links.new(separate.outputs[2], ramp.inputs[0])
    ramp.color_ramp.elements[0].color = (0.886, 0.872, 0.81, 1)
    ramp.color_ramp.elements[1].position = 0.39
    ramp.color_ramp.elements[1].color = (0.214, 0.44, 0.82, 1)
    tree.links.new(ramp.outputs[0], tree.nodes["Background"].inputs[0])


def render(path, views, width=1220, samples=6, out=None):
    info = read(path.with_suffix(".json"))
    if info["glb_sha256"] != sha256_file(path):
        raise ValueError("Quarter and digest differ")
    out = (out or path.parent).resolve()
    out.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    scene = bpy.context.scene
    count = sum(len(o.data.polygons) for o in scene.objects if o.type == "MESH")
    if info["triangles"] != count:
        raise ValueError("Triangle loss on reload")
    sc, sun = setup(width, samples)
    ground = sc.objects["Plane"]
    q = (info.get("span_m", 44) - 44) * 0.5
    ground.location = (q, -q, -0.198)
    ground.scale = (6, 6, 6)
    sc.render.film_transparent = False
    sc.view_settings.exposure = -0.092
    sky(sc)
    sun.data.energy = 4.15
    sun.data.angle = math.radians(3.2)
    cam = sc.camera
    cam.data.clip_end = 3200
    shots = viewpoints(info)
    for name in views:
        eye, target, lens, aspect, shift = shots[name]
        sc.render.resolution_y = round(width / aspect)
        cam.location = eye
        cam.data.sensor_fit = "HORIZONTAL"
        cam.data.type = "ORTHO" if lens < 0 else "PERSP"
        cam.data.ortho_scale = abs(lens)
        cam.data.lens = abs(lens)
        cam.data.shift_y = shift
        look(cam, Vector(target) - Vector(eye))
        look(
            sun,
            (0.57, -0.77, -0.789)
            if name
            not in ("hub", "town", "down", "turn", "pavilion", "greenhouse", "fountain")
            else (-0.733, 0.611, -0.91),
        )
        sc.render.filepath = str(out / (name + ".png"))
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("views", nargs="+")
    p.add_argument("--width", type=int, default=1220)
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--out", type=Path)
    render(**vars(p.parse_args()))
