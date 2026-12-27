"""Reopen local Blender masters in a fresh process, including separate court layers."""

import argparse
import math
from pathlib import Path
import numpy as np
from .addresses import read
from ...receipts import atomic_write_json, sha256_file


def inspect(path):
    import bpy

    digest = sha256_file(path)
    folder = path.parent
    if (folder / "building.json").is_file():
        source = read(folder / "building.json")
        expected = source["blend_sha256"]
        doors = source["doors"]
    else:
        source = read(
            folder
            / ("garden.json" if (folder / "garden.json").is_file() else "proof.json")
        )
        expected = source["files"][path.name]
        doors = {}
    if expected != digest:
        raise ValueError(f"{path} differs from its manifest")
    bpy.ops.wm.open_mainfile(
        filepath=str(path.resolve()), load_ui=False, use_scripts=False
    )
    objects = list(bpy.context.scene.objects)
    meshes = [o for o in objects if o.type == "MESH"]
    issues = []
    hinges = {o.name: o for o in objects if "swing_degrees" in o}
    if set(hinges) != set(doors):
        issues.append("Doors differ from the blueprint")
    for key in hinges.keys() & doors.keys():
        item = hinges[key]
        spec = doors[key]
        if (
            abs(item["swing_degrees"] - spec["degrees"]) > 1e-4
            or math.dist(item.matrix_world.translation, spec["origin"]) > 1e-5
        ):
            issues.append(key + " hinge")
    maps = set()
    uv_count = 0
    textured = 0
    for o in meshes:
        mesh = o.data
        if not len(mesh.vertices) or not len(mesh.polygons) or not len(mesh.materials):
            issues.append(o.name + " empty mesh or palette")
        current = set()
        for mat in mesh.materials:
            if mat is not None and mat.node_tree:
                current.update(
                    t.image
                    for t in mat.node_tree.nodes
                    if t.type == "TEX_IMAGE" and t.image
                )
        if current:
            textured += 1
            maps.update(current)
            if not mesh.uv_layers.active:
                issues.append(o.name + " missing UV layer")
        if mesh.uv_layers.active:
            uv_count += 1
            uv = mesh.uv_layers.active.uv
            a = np.empty(2 * len(uv), np.float32)
            uv.foreach_get("vector", a)
            if not np.isfinite(a).all() or (current and np.ptp(a) < 1e-6):
                issues.append(o.name + " invalid UV")
    for image in maps:
        if not image.packed_file or min(image.size) < 1:
            issues.append(image.name + " missing pixels")
    if not meshes:
        issues.append("No mesh objects")
    return dict(
        passed=not issues,
        sha256=digest,
        objects=len(objects),
        meshes=len(meshes),
        textured=textured,
        uv=uv_count,
        images=len(maps),
        hinges=len(hinges),
        collections=len(bpy.data.collections),
        issues=issues,
    )


def run(out, paths):
    results = {}
    for path in paths:
        result = inspect(path)
        results[str(path)] = result
        print(path, result, flush=True)
        atomic_write_json(out, results)
    return all(r["passed"] for r in results.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    raise SystemExit(0 if run(**vars(p.parse_args())) else 1)
