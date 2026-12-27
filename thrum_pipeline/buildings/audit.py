"""Probe the compiled geometry, including the negative space and moving leaves."""

import argparse
import json
from math import radians
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..receipts import atomic_write_json, sha256_file
from .hall import THICKNESS
from .joinery import EDGE_SETBACK, leaf_span
from .section import Assembly, SIDES, outline


def tree(obj):
    return BVHTree.FromPolygons(
        [obj.matrix_world @ v.co for v in obj.data.vertices],
        [p.vertices[:] for p in obj.data.polygons],
        all_triangles=True,
    )


def audit(directory):
    data = json.loads((directory / "building.json").read_text())
    path = directory / "building.glb"
    if data["glb_sha256"] != sha256_file(path):
        raise ValueError("GLB and companion belong to different builds")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    s = Assembly(data["design"])
    results = {}
    failures = []
    for side in SIDES:
        s.side = side
        wall = tree(scene.objects["Shell." + side])
        direction = Vector(s.world(0, 1, 0)) - Vector(s.world(0, 0, 0))
        for i, a in enumerate(s.spec["walls"][side]):
            key = f"{side}.{a['kind']}.{i}"
            portal = a["kind"] == "door"
            pane = None if portal else tree(scene.objects[key + ".Glass"])
            shape = np.array(outline(a), dtype=np.float32)
            errors = checked = clear = obscured = 0
            for z in np.arange(
                a["sill"] - 0.065, a["sill"] + a["height"] + 0.08, 0.035
            ):
                for x in np.arange(
                    a["center"] - a["width"] / 2 - 0.065,
                    a["center"] + a["width"] / 2 + 0.08,
                    0.035,
                ):
                    margin = cv2.pointPolygonTest(shape, (x, z), True)
                    if abs(margin) < 0.0001:
                        continue
                    checked += 1
                    origin = Vector(s.world(x, -0.25, z))
                    distance = wall.ray_cast(origin, direction, 0.7)[3]
                    if (margin > 0 and distance is not None) or (
                        margin < 0
                        and (distance is None or abs(distance - 0.25) > 0.0001)
                    ):
                        errors += 1
                    if pane is not None:
                        d = pane.ray_cast(origin, direction, 0.7)[3]
                        if (margin > 0 and (d is None or abs(d - 0.42) > 0.0001)) or (
                            margin < 0 and d is not None
                        ):
                            errors += 1
                    if margin > 0.055:
                        hit, _, _, _, obj, _ = scene.ray_cast(
                            depsgraph, origin, direction, distance=0.7
                        )
                        if hit and obj.name.startswith(
                            key + ".Leaf" if portal else key + ".Glass"
                        ):
                            clear += 1
                        elif (
                            portal
                            and hit
                            and obj.name == key + ".Jamb"
                            and margin < 0.08
                        ):
                            obscured += 1
                        elif (
                            portal
                            and not hit
                            and (
                                abs(x - a["center"])
                                < a["width"] / 2
                                - EDGE_SETBACK
                                - leaf_span(a["width"])
                                + 0.0001
                                or 0.068 < margin < 0.079
                            )
                        ):
                            continue
                        elif hit and not portal and obj.name == key + ".Iron":
                            obscured += 1
                        else:
                            errors += 1
            if errors or not clear or (not portal and not obscured):
                failures.append(key)
            results[key] = dict(
                samples=checked, mismatches=errors, leaf_or_glass=clear, frame=obscured
            )

    doors = data["doors"]
    for name, info in doors.items():
        leaf = scene.objects[name]
        leaf.rotation_mode = "XYZ"
        if (leaf.location - Vector(info["origin"])).length > 0.0001:
            failures.append(name + " pivot")
    fixed = {obj.name: tree(obj) for obj in scene.objects if obj.name not in doors}
    pipe_contacts = []
    for side in ("left", "right"):
        pipe = fixed.get("Rain." + side)
        if pipe is None:
            continue
        for name, obj in fixed.items():
            if (
                name.startswith(side + ".")
                and name.endswith(".Arch")
                and pipe.overlap(obj)
            ):
                pipe_contacts.append(name)
    if pipe_contacts:
        failures.append("downpipe interference")
    contacts = []
    for angle in range(0, 91):
        dynamic = {}
        for name, info in doors.items():
            scene.objects[name].rotation_euler.z = radians(info["degrees"] * angle / 90)
        bpy.context.view_layer.update()
        for name in doors:
            bvh = tree(scene.objects[name])
            for other, target in {**fixed, **dynamic}.items():
                if bvh.overlap(target):
                    contacts.append([angle, name, other])
            dynamic[name] = bvh
    if contacts:
        failures.append("door sweep")
    blocked = 0
    for side, wall in s.spec["walls"].items():
        s.side = side
        for a in wall:
            if a["kind"] != "door":
                continue
            direction = Vector(s.world(0, 1, 0)) - Vector(s.world(0, 0, 0))
            for x in np.linspace(-0.5, 0.5, 21):
                for z in np.linspace(0.035, 2.1, 43):
                    origin = Vector(s.world(a["center"] + x, -1.15, a["sill"] + z))
                    if scene.ray_cast(
                        depsgraph, origin, direction, distance=1.15 + THICKNESS + 0.5
                    )[0]:
                        blocked += 1
            if blocked:
                failures.append(f"{side}: {blocked} blocked passage rays")
    report = dict(
        glb_sha256=data["glb_sha256"],
        openings=results,
        contacts=contacts,
        pipe_contacts=pipe_contacts,
        swing_samples=91,
        passage_rays=903,
        blocked_passage_rays=blocked,
        failures=failures,
        passed=not failures,
    )
    atomic_write_json(directory / "audit.json", report)
    print(sum(r["samples"] for r in results.values()), "rays", failures, contacts[:6])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    raise SystemExit(0 if audit(p.parse_args().directory)["passed"] else 1)
