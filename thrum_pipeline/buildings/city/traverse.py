"""Measure the actual viewer camera and likely body conflicts on the reloaded stair."""

from bisect import bisect_right
from pathlib import Path
import json
import subprocess
from math import radians
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


def samples(manifest, count=1000):
    script = Path(__file__).with_name("export-route.mjs")
    raw = subprocess.check_output(["node", script, manifest, str(count)])
    return np.asarray(json.loads(raw), np.float64)


def probe(scene, manifest):
    # Test the same simultaneous open pose as the browser and sample every slider step.
    data = json.loads(manifest.read_text())
    for name, info in data["doors"].items():
        obj = scene.objects[name]
        obj.rotation_mode = "XYZ"
        obj.rotation_euler.z = radians(info["degrees"])
    bpy.context.view_layer.update()
    path = samples(manifest)
    verts = []
    tris = []
    names = []
    limits = []
    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        xyz = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", xyz)
        mat = np.array(obj.matrix_world)
        ijk = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", ijk)
        tris.extend((ijk.reshape(-1, 3) + len(verts)).tolist())
        verts.extend((xyz.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3]).tolist())
        limits.append(len(tris))
        names.append(obj.name)
    tree = BVHTree.FromPolygons(verts, tris, all_triangles=True)
    stats = []
    for height, radius in [
        (0, 0.18),
        (0.135, 0.145),
        (-0.28, 0.26),
        (-0.51, 0.26),
        (-0.76, 0.24),
        (-1.0, 0.207),
        (-1.18, 0.15),
    ]:
        distances = []
        for i, (eye, _) in enumerate(path):
            _, _, triangle, dist = tree.find_nearest(eye + [0, 0, height])
            distances.append((dist, i, names[bisect_right(limits, triangle)]))
        distance, k, name = min(distances)
        stats.append(
            dict(
                eye_offset=height,
                radius_m=radius,
                closest_m=round(distance, 4),
                at=k,
                object=name,
                conflicts=sum(d < radius for d, _, _ in distances),
            )
        )
    return dict(
        passed=not any(r["conflicts"] for r in stats),
        positions=len(path),
        length_m=round(
            float(np.linalg.norm(np.diff(path[:, 0], axis=0), axis=-1).sum()), 3
        ),
        checks=stats,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(folder / "building.glb"))
    print(probe(bpy.context.scene, folder / "building.json"))
