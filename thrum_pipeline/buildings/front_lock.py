"""Reject proposed side changes that disturb an already accepted front camera."""

import argparse
import json
from pathlib import Path

import bpy
import cv2
import numpy as np

from ..receipts import atomic_write_json, sha256_file
from .locks import bvh


def read(directory):
    data = json.loads((directory / "building.json").read_text())
    path = directory / "building.glb"
    if data["glb_sha256"] != sha256_file(path):
        raise ValueError(f"Stale package at {directory}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    return data, bvh(bpy.context.scene.objects)


def compare(original, candidate, density=80):
    first, a = read(original)
    second, b = read(candidate)
    spec = first["design"]
    width = round((spec["width"] + 1.5) * density)
    height = round((spec["eaves"] + spec["rise"] + 1.5) * density)
    y0 = -spec["depth"] / 2 - 2.0
    depths = np.full((2, height, width), -1, dtype=np.float32)
    for row in range(height):
        z = (height - row - 0.5) / density - 0.2
        for col in range(width):
            origin = ((col + 0.5 - width / 2) / density, y0, z)
            for i, scene in enumerate((a, b)):
                d = scene.ray_cast(origin, (0, 1, 0))[3]
                if d is not None:
                    depths[i, row, col] = d
    u, v = depths.view(np.uint32)
    changed = u != v
    silhouette = (depths[0] < 0) != (depths[1] < 0)
    frame = np.full((height, width, 3), (37, 30, 23), np.uint8)
    frame[depths[0] >= 0] = [168, 162, 136]
    frame[changed] = [28, 91, 251]
    frame[silhouette] = [217, 56, 232]
    cv2.imwrite(str(candidate / "front-lock.png"), frame)
    report = dict(
        original=first["glb_sha256"],
        candidate=second["glb_sha256"],
        pixels_per_metre=density,
        hits=int((depths[0] >= 0).sum()),
        total=int(changed.size),
        changed=int(changed.sum()),
        silhouette=int(silhouette.sum()),
        max_difference_m=float(
            np.max(np.abs(depths[0] - depths[1]), where=~silhouette, initial=0)
        ),
        passed=not changed.any() and bool((depths[0] >= 0).any()),
    )
    print(report)
    atomic_write_json(candidate / "front-lock.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--density", type=int, default=80)
    raise SystemExit(0 if compare(**vars(p.parse_args()))["passed"] else 1)
