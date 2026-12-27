"""Photograph exported room geometry in Cycles. No postprocessing or source images."""

import argparse
from pathlib import Path
from math import radians
import bpy
from mathutils import Vector
from ....receipts import atomic_write_json, sha256_file
from ...review import look, setup
from ..addresses import read
from ..walk.windows import shots


def cameras(metadata):
    w = metadata["design"]["width"]
    g, a, b, *rest = metadata["levels"]
    return {
        **shots(metadata),
        "books": ((1.128, 1.279, g + 1.528), (2.447, 6.17, g + 1.461), 25),
        "corner": ((4.083, 5.21, g + 1.437), (0.93, 3.55, g + 1.42), 28),
        "checkout": ((1.331, 1.302, g + 1.31), (3.487, 3.13, g + 1.343), 41),
        "stack": ((1.225, 3.035, g + 1.328), (2.221, 4.356, g + 0.88), 52),
        "shelves": ((1.418, 1.721, g + 1.418), (0.575, 2.978, g + 1.282), 47),
        "home": ((w - 2.85, 1.067, a + 1.626), (1.228, 2.03, a + 0.932), 23),
        "sofa": ((3.613, 0.759, a + 1.34), (1.538, 2.123, a + 0.921), 28),
        "coffee": ((2.986, 0.826, a + 0.946), (1.656, 1.48, a + 0.526), 49),
        "seam": ((2.977, 1.476, a + 0.837), (2.472, 2.436, a + 0.674), 62),
        "reverse": ((0.652, 1.32, a + 1.52), (w - 0.963, 1.882, a + 1.128), 25),
        "sleep": ((w - 2.514, 1.121, b + 1.531), (1.641, 1.929, b + 0.966), 25),
        "lightwell": ((w - 1.865, 6.17, a + 0.648), (w - 0.84, 7.89, a + 1.456), 23),
        "trade": ((w * 0.5, 1.367, g + 1.55), (w * 0.331, 6.11, g + 1.308), 23),
        "kitchen": (
            (w * 0.478, metadata["design"]["depth"] + 0.55, a + 1.53),
            (0.891, metadata["design"]["depth"] + 2.945, a + 1.176),
            24,
        ),
    }


def render(
    base, out, views, width=1216, samples=10, daylight=False, threads=5, focus=True
):
    info = read(base / "building.json")
    glb = base / "building.glb"
    if info["glb_sha256"] != sha256_file(glb):
        raise ValueError("Stale export")
    shots = cameras(info)
    out.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb.resolve()))
    sc, sun = setup(width, samples)
    sc.render.threads = threads
    sc.render.resolution_y = round(width * 0.65625)
    sc.render.use_persistent_data = True
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = (
        1.069 if daylight else 0.325
    )
    sun.data.energy = 4.53 if daylight else 0.28
    sun.data.angle = radians(2.6)
    look(sun, (-0.8 if daylight else 0.39, 1.1, -0.614))
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 5
    sc.cycles.sample_clamp_indirect = 7
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.seed = 8174
    sc.view_settings.exposure = 0.602 if daylight else 1.03
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.render.film_transparent = False
    cam = sc.camera
    cam.data.dof.use_dof = focus
    cam.data.dof.aperture_blades = 8
    cam.data.dof.aperture_fstop = 5.6
    next(o for o in sc.objects if o.name == "Plane").location.z = -0.025
    # Lamps are already specified in the coordinate system of the export.
    for light in info["lights"]:
        lamp = bpy.data.lights.new("Practical", type="POINT")
        lamp.energy = light["energy"] * (0.62 if daylight else 1.415)
        lamp.color = (1, 0.736, 0.488)
        lamp.shadow_soft_size = light["soft"] * 0.745
        ob = bpy.data.objects.new("Practical", lamp)
        sc.collection.objects.link(ob)
        ob.location = light["position"]
    for tag in views:
        pos, aim, lens = shots[tag]
        cam.location = pos
        cam.data.lens = lens
        cam.data.dof.focus_distance = (Vector(aim) - Vector(pos)).length
        cam.data.dof.aperture_fstop = 4.4 if lens >= 40 else 6.3
        look(cam, Vector(aim) - Vector(pos))
        output = out / (tag + ".png")
        sc.render.filepath = str(output.resolve())
        bpy.ops.render.render(write_still=True)
        atomic_write_json(
            output.with_suffix(".json"),
            dict(
                glb=info["glb_sha256"],
                camera=pos,
                target=aim,
                lens=lens,
                daylight=daylight,
                focus=focus,
                width=width,
                samples=samples,
                source=sha256_file(Path(__file__)),
                sha256=sha256_file(output),
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("views", nargs="+")
    cli.add_argument("--width", type=int, default=1216)
    cli.add_argument("--samples", type=int, default=10)
    cli.add_argument("--threads", type=int, default=5)
    cli.add_argument("--daylight", action="store_true")
    cli.add_argument("--pinhole", action="store_false", dest="focus")
    render(**vars(cli.parse_args()))
