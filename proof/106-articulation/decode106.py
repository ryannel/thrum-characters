"""Sample the unmodified standard glTF import in a clean Blender process."""

import argparse
from time import monotonic
import bpy
import numpy as np
from cache100 import ROOT, valid, read, write, digest
from master import AXES

OUT = ROOT / ".cache/review106"


def run(tag):
    root = OUT / valid(tag)
    doc = read(root / "export.json")
    path = root / "portrait.glb"
    if doc["clip"] != digest(path):
        raise ValueError("Check file")
    tick = monotonic()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = doc["fps"]
    scene.render.fps_base = 1.0
    if bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=False) != {
        "FINISHED"
    }:
        raise RuntimeError("Import failed")
    if (
        len(bpy.data.actions) != 1
        or len(bpy.data.armatures) != 1
        or len(bpy.data.armatures[0].bones) != 4
    ):
        raise ValueError("Check action or rig")
    start, end = bpy.data.actions[0].frame_range
    if abs(start) > 1e-4 or abs(end - (doc["length"] - 1) / doc["steps"]) > 1e-4:
        raise ValueError("Unexpected time domain")
    pack = []
    triangles = []
    for name, row in doc["parts"].items():
        obj = bpy.data.objects[name]
        data = obj.data
        count = row["vertices"]
        if (
            len(data.vertices) != count
            or len(data.polygons) != row["triangles"]
            or len(data.loops) != 3 * row["triangles"]
            or (len(data.shape_keys.key_blocks) - 1 if data.shape_keys else 0)
            != row["targets"]
            or len(data.materials) != 1
            or data.materials[0].name != name
        ):
            raise ValueError(f"Mesh topology or morph count changed on {name}")
        sites = np.empty(count, dtype="f")
        data.attributes["_SITE"].data.foreach_get("value", sites)
        ix = sites.astype("i")
        if not (
            np.array_equal(ix, sites)
            and np.unique(ix).size == len(ix)
            and ix.min() >= 0
            and ix.max() < doc["count"]
        ):
            raise ValueError("Lost provenance")
        tri = np.empty(len(data.loops), dtype="i")
        data.loops.foreach_get("vertex_index", tri)
        triangles.append(ix[tri])
        pack.append((obj, ix, np.empty((count, 3), dtype="f")))
    with (root / "blender.tri").open("xb") as f:
        np.concatenate(triangles).tofile(f)
    seam = 0.0
    y = np.empty((doc["count"], 3), dtype="f")
    with (root / "blender.raw").open("xb") as f:
        for i in range(doc["length"]):
            scene.frame_set(i // doc["steps"], subframe=i % doc["steps"] / doc["steps"])
            deps = bpy.context.evaluated_depsgraph_get()
            y.fill(np.nan)
            for obj, ix, q in pack:
                now = obj.evaluated_get(deps)
                now.data.vertices.foreach_get("co", q.ravel())
                T = np.asarray(now.matrix_world)
                xyz = (q @ T[:3, :3].T + T[:3, 3]) @ AXES * 1000
                same = np.isfinite(y[ix, 0])
                if same.any():
                    seam = max(
                        seam,
                        float(np.linalg.norm(xyz[same] - y[ix[same]], axis=1).max()),
                    )
                y[ix] = xyz
            if not np.isfinite(y).all():
                raise ValueError("Invalid sample")
            y.tofile(f)
    report = dict(
        reader="blender",
        version=bpy.app.version_string,
        clip=doc["clip"],
        manifest=digest(root / "export.json"),
        samples=digest(root / "blender.raw"),
        triangles=digest(root / "blender.tri"),
        seam=seam,
        seconds=round(monotonic() - tick, 2),
    )
    write(root / "blender.json", report)
    print(tag, seam, report["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(**vars(cli.parse_args()))
