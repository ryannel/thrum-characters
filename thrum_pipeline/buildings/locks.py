"""Measure which camera-ray locks survive exporting a different level of detail."""

import argparse
import json
from math import cos, sin, tau
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..receipts import atomic_write_json, sha256_file


def bvh(objects):
    points, triangles = [], []
    for obj in objects:
        start = len(points)
        points.extend(obj.matrix_world @ v.co for v in obj.data.vertices)
        triangles.extend(
            tuple(i + start for i in p.vertices) for p in obj.data.polygons
        )
    return BVHTree.FromPolygons(points, triangles, all_triangles=True)


def cameras(design, res):
    """Orthographic orbit rising from street level to the roof."""
    target = Vector((0, 0, (design["eaves"] + design["rise"]) / 2))
    diagonal = np.hypot(design["width"], design["depth"]) + 2
    height = design["eaves"] + design["rise"] + 2.2
    pitch = max(diagonal, 2 * (height + diagonal * sin(0.385))) / res
    for i in range(8):
        angle = tau * i / 8
        tilt = i * 0.055
        right = Vector((cos(angle), sin(angle), 0))
        forward = Vector((-sin(angle) * cos(tilt), cos(angle) * cos(tilt), -sin(tilt)))
        down = forward.cross(right)
        origin = (
            target - forward * 40 - (right * res + down * (res // 2)) * (pitch * 0.5)
        )
        yield origin, forward, right * pitch, down * pitch


def sample(directory, res):
    data = json.loads((directory / "building.json").read_text())
    path = directory / "building.glb"
    if data["glb_sha256"] != sha256_file(path):
        raise ValueError(f"Stale package at {directory}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    objects = list(bpy.context.scene.objects)
    layers = {
        "walls": bvh(o for o in objects if o.name.startswith("Shell.")),
        "glass": bvh(o for o in objects if o.name.endswith(".Glass")),
        "all": bvh(objects),
    }
    depths = np.full((8, res // 2, res, 3), -1, dtype=np.float32)
    for i, (origin, ray, right, down) in enumerate(cameras(data["design"], res)):
        for y in range(res // 2):
            start = origin + down * (y + 0.5)
            for x in range(res):
                p = start + right * (x + 0.5)
                for k, layer in enumerate(layers.values()):
                    distance = layer.ray_cast(p, ray)[3]
                    if distance is not None:
                        depths[i, y, x, k] = distance
    return data, depths


def compare(directory, res=384):
    main, hero = sample(directory, res)
    lod, far = sample(directory / "lod1", res)
    if main["design_sha256"] != lod["design_sha256"]:
        raise ValueError("Mismatched design")
    changed = hero.view(np.uint32) != far.view(np.uint32)
    visual = np.zeros((*hero.shape[:-1], 3), dtype=np.uint8)
    visual[:] = [34, 27, 19]
    visual[hero[..., 2] >= 0] = [97, 96, 81]
    visual[hero[..., 1] >= 0] = [195, 178, 63]
    visual[changed[..., 2]] = [55, 166, 229]
    visual[changed[..., :2].any(axis=3)] = [56, 37, 255]
    cv2.imwrite(
        str(directory / "locks.png"),
        np.vstack([np.hstack(v) for v in np.split(visual, 2)]),
    )
    report = dict(
        near=main["glb_sha256"],
        far=lod["glb_sha256"],
        samples_per_layer=hero[..., 0].size,
    )
    for k, key in enumerate(("walls", "glass", "all")):
        visible = (hero[..., k] >= 0) | (far[..., k] >= 0)
        misses = (hero[..., k] >= 0) != (far[..., k] >= 0)
        report[key] = dict(
            hits=int(visible.sum()),
            changed=int(changed[..., k].sum()),
            silhouette_delta=int(misses.sum()),
            over_1mm=int(((abs(hero[..., k] - far[..., k]) > 0.001) & ~misses).sum()),
        )
    report["passed"] = all(
        report[k]["hits"] and not report[k]["changed"] for k in ("walls", "glass")
    )
    atomic_write_json(directory / "locks.json", report)
    print(report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--res", type=int, default=384)
    args = p.parse_args()
    raise SystemExit(0 if compare(args.directory, args.res)["passed"] else 1)
