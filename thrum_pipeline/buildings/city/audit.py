"""Reopen GLB geometry. Check doors, walkable room targets and the staircase."""

import argparse
from pathlib import Path
import json
from math import radians
import bpy
import cv2
import numpy as np
from mathutils import Vector
from ..audit import tree
from ...receipts import atomic_write_json, sha256_file
from .plan import STAIR_Y, Plan
from .traverse import probe


def sweep(scene, doors):
    fixed = {o.name: tree(o) for o in scene.objects if o.name not in doors}
    for name, info in doors.items():
        leaf = scene.objects[name]
        leaf.rotation_mode = "XYZ"
        if (leaf.location - Vector(info["origin"])).length > 0.0001:
            raise ValueError(f"{name} hinge moved")
    collisions = []
    for f in range(91):
        for name, info in doors.items():
            scene.objects[name].rotation_euler.z = radians(info["degrees"] * f / 90)
        bpy.context.view_layer.update()
        dynamic = {}
        for name in doors:
            bvh = tree(scene.objects[name])
            for other, target in {**fixed, **dynamic}.items():
                if bvh.overlap(target):
                    collisions.append([f, name, other])
            dynamic[name] = bvh
    return collisions


def stair_checks(scene, p):
    deps = bpy.context.evaluated_depsgraph_get()
    samples = 0
    clear = 20.0
    errors = []
    mid = (p.stair_x + 0.06 + p.w - 0.22) * 0.5
    west, east = mid - 0.62, mid + 0.62
    for stair in p.stairs:
        n = stair["risers"] // 2
        rise, going, run = stair["rise"], stair["going"], stair["run"]
        z = stair["from_m"]
        y = STAIR_Y + run
        path = [(east, STAIR_Y - 0.31, z)]
        path.extend(
            (east, STAIR_Y + going * (i + 0.5), z + (i + 1) * rise)
            for i in range(n - 1)
        )
        path.extend(
            (x, yy, z + n * rise)
            for x, yy in [
                (east, y + 0.25),
                (east, y + 0.57),
                (mid, y + 0.57),
                (west, y + 0.57),
                (west, y + 0.25),
            ]
        )
        path.extend(
            (west, y - going * (i + 0.5), z + (n + i + 1) * rise) for i in range(n - 1)
        )
        path.append((west, STAIR_Y - 0.31, stair["to_m"]))
        for x, y, z in path:
            for dx in (-0.26, 0, 0.26):
                samples += 1
                pos = Vector((x + dx, y, z + 0.04))
                hit, at, _, _, obj, _ = scene.ray_cast(
                    deps, pos, Vector((0, 0, -1)), distance=0.11
                )
                if not hit or abs(at.z - z) > 0.004:
                    errors.append(["tread", list(pos), obj.name if hit else "miss"])
                hit, at, _, _, obj, _ = scene.ray_cast(
                    deps, pos, Vector((0, 0, 1)), distance=20.0
                )
                if hit:
                    clear = min(clear, float(at.z - z))
                    if at.z - z < 2.0:
                        errors.append(["head", list(pos), obj.name])
    return dict(vertical_rays=samples * 2, headroom_m=round(clear, 4), errors=errors)


def project(scene):
    """Rasterise the union of solid triangles between ankle and head conservatively."""
    triangles = []
    support = []
    for obj in scene.objects:
        mesh = obj.data
        verts = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", verts)
        v = np.reshape(verts, (-1, 3))
        m = np.asarray(obj.matrix_world)
        vertices = v @ m[:3, :3].T + m[:3, 3]
        ix = np.empty(len(mesh.polygons) * 3, np.int32)
        mesh.polygons.foreach_get("vertices", ix)
        tri = vertices[ix.reshape(-1, 3)]
        triangles.append(tri)
        if obj.name.endswith((".Slab", ".Portals")):
            support.append(tri)
    return np.concatenate(triangles), np.concatenate(support)


def routes(scene, p, rooms, out):
    tri, support = project(scene)
    scale = 52

    def coords(x, y):
        return round(scale * (x + 0.3)), round(scale * (y + 1))

    w, h = coords(p.w + 0.3, p.depth + p.extra + 0.3)
    sheets = []
    results = []

    def draw(mask, faces, color):
        points = np.rint((faces[:, :, :2] + [0.3, 1]) * scale).astype(np.int32)
        for t in points:
            cv2.fillConvexPoly(mask, t, color)

    for i, z in enumerate(p.levels):
        walk = np.zeros((h, w), np.uint8)
        draw(walk, support[(abs(support[:, :, 2] - z) < 0.0002).all(1)], 255)
        if i == 0:
            # Only extend the pavement at actual entrances.
            entries = [("Shop", [p.shop_entry, -0.37])]
            if not p.through_shop:
                entries.append(("Home", [p.w - 1.03, -0.37]))
            for _, (x, _) in entries:
                cv2.rectangle(
                    walk, coords(x - 0.42, -0.9), coords(x + 0.42, 0.16), 255, -1
                )
        walls = np.zeros_like(walk)
        draw(
            walls,
            tri[(tri[:, :, 2].max(1) > z + 0.055) & (tri[:, :, 2].min(1) < z + 1.93)],
            255,
        )
        free = cv2.bitwise_and(walk, cv2.bitwise_not(walls))
        distance = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        _, regions = cv2.connectedComponents(
            (distance >= scale * 0.28).astype(np.uint8), connectivity=4
        )
        center = (p.stair_x + 0.06 + p.w - 0.22) * 0.5
        targets = [(r["name"], r["target"][:2]) for r in rooms if r["level"] == f"F{i}"]
        targets += (
            [("Up", [center + 0.62, STAIR_Y - 0.45])] if i < len(p.stairs) else []
        )
        targets += [("Down", [center - 0.62, STAIR_Y - 0.45])] if i else entries

        def region(x, y):
            a, b = coords(x, y)
            return int(regions[b, a])

        retail = region(p.shop_entry, -0.37) if not i else -1
        landing = (
            region(center - 0.62, STAIR_Y - 0.45)
            if i
            else retail
            if p.through_shop
            else region(p.w - 1.03, -0.37)
        )
        diagram = np.full((h, w, 3), (242, 244, 241), np.uint8)
        diagram[walk > 0] = (207, 210, 203)
        diagram[regions == landing] = (182, 193, 96)
        diagram[regions == retail] = (103, 182, 242)
        diagram[walls > 0] = (53, 54, 34)
        for name, point in targets:
            expected = (
                retail
                if not i and name not in ("Up", "Home", "Private entrance")
                else landing
            )
            got = region(*point)
            ok = expected > 0 and got == expected
            results.append(
                dict(floor=i, room=name, point=point, component=got, passed=ok)
            )
            cv2.circle(
                diagram, coords(*point), 6, (247, 246, 255) if ok else (31, 13, 251), -1
            )
        sheets.append(diagram[::-1])
    cv2.imwrite(str(out / "access.png"), np.hstack(sheets))
    return results


def audit(directory, out=None):
    out = out or directory
    out.mkdir(exist_ok=True, parents=True)
    data = json.loads((directory / "building.json").read_text())
    path = directory / "building.glb"
    if data["glb_sha256"] != sha256_file(path) or data["mode"] != "full":
        raise ValueError("Enterable asset and matching manifest required")
    p = Plan(data["design"], 0, "full")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    scene = bpy.context.scene
    contacts = sweep(scene, data["doors"])
    walk = probe(scene, directory / "building.json")
    stairs = stair_checks(scene, p)
    paths = routes(scene, p, data["rooms"], out)
    blocked = [r for r in paths if not r["passed"]]
    report = dict(
        passed=walk["passed"] and not (contacts or stairs["errors"] or blocked),
        glb_sha256=data["glb_sha256"],
        hinges=len(data["doors"]),
        poses=91,
        collisions=contacts,
        stair=stairs,
        walkthrough=walk,
        paths=paths,
    )
    atomic_write_json(out / "audit.json", report)
    print("contact pairs", sorted(set((a, b) for _, a, b in contacts))[:10])
    print("stair", stairs["headroom_m"], stairs["errors"][:4])
    print("blocked", [(item["floor"], item["room"]) for item in blocked])
    print(
        "walkthrough",
        walk["length_m"],
        "m",
        [r for r in walk["checks"] if r["conflicts"]],
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path)
    raise SystemExit(0 if audit(**vars(parser.parse_args()))["passed"] else 1)
