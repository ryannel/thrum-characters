"""Audit the assembled GLB for real holes, frames and recessed upper glass.

Use the survey to decide *where* to look. A depth match between two exports
alone would not catch a wall left inside a window in both versions.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import cv2
from ...receipts import atomic_write_json, sha256_file
from ...verify.glb_audit import parse_glb_chunks
from .cell import triangles


def expected(path, manifest):
    if "design" in manifest:
        yield manifest, 0
        return
    for lot in manifest["lots"]:
        if lot["mode"] == "public":
            continue
        data = json.loads((path.parent / lot["path"] / "building.json").read_text())
        if data["glb_sha256"] != lot["glb_sha256"] or data["id"] != lot["id"]:
            raise ValueError(f"Stale building records for {lot['id']}")
        yield data, lot["offset"]


def opacity(doc, blob, material):
    """Decode the leaf material's coverage once per mesh, with the GLB cutoff."""
    pbr = material["pbrMetallicRoughness"]
    image = doc["textures"][pbr["baseColorTexture"]["index"]]["source"]
    view = doc["bufferViews"][doc["images"][image]["bufferView"]]
    data = np.frombuffer(
        blob, np.uint8, count=view["byteLength"], offset=view.get("byteOffset", 0)
    )
    pixels = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.ndim != 3 or pixels.shape[2] != 4:
        raise ValueError("Missing alpha on a cutout")
    factor = pbr.get("baseColorFactor", [1.0] * 4)[3]
    return pixels[:, :, 3] * factor >= 255 * material.get("alphaCutoff", 0.5)


def covers(x, z, points, tex, mask):
    """Interpolate UVs on a horizontal probe and sample the original alpha texel."""
    a, b, c = points[:, :2].astype(float)
    q, r = np.linalg.solve(np.stack([b - a, c - a], axis=1), [x, z] - a)
    u, v = (np.array([1 - q - r, q, r]) @ tex) % 1
    h, w = mask.shape
    return bool(mask[int(v * h), int(u * w)])


def collision_model(path):
    import bpy  # noqa: F401  registers mathutils in the Python wheel
    from mathutils.bvhtree import BVHTree

    doc, blob = parse_glb_chunks(path)
    verts = []
    tris = []
    owners = []
    cutouts = {}
    count = 0
    for name, i, attrs, ix in triangles(doc, blob):
        # The exported GLB uses Y up, Z toward the street. Cull distant geometry
        # only. A beam or wall in front of a pane is a real obstruction.
        points = attrs["POSITION"]
        eligible = (points[ix, 1].max(axis=1) > 3.50) & (
            points[ix, 2].max(axis=1) > -0.266
        )
        if not eligible.any():
            continue
        ix = ix[eligible]
        mat = doc["materials"][i]
        if mat.get("alphaMode") == "MASK":
            mask = opacity(doc, blob, mat)
            for idx, face in enumerate(ix, len(tris)):
                cutouts[idx] = (points[face], attrs["TEXCOORD_0"][face], mask)
        ids, order = np.unique(ix.reshape(-1), return_inverse=True)
        verts.extend(points[ids].tolist())
        tris.extend((order.reshape(-1, 3) + count).tolist())
        owners.extend([(name, doc["materials"][i]["name"])] * len(ix))
        count += len(ids)
    if not tris:
        raise ValueError("No street faces in the export")
    mesh = BVHTree.FromPolygons(verts, tris, all_triangles=True)

    def hit(x, z, behind=False, kerb=False):
        # The structural probe starts just outside the projecting trim. A second,
        # independent sightline includes lamps, awnings and tree crowns.
        start = 6.0 if kerb else (-0.18 if behind else 0.315)
        end = -0.263
        while start > end:
            pos, _, idx, _ = mesh.ray_cast((x, z, start), (0, 0, -1), start - end)
            if pos is None:
                break
            if idx not in cutouts or covers(x, z, *cutouts[idx]):
                return *owners[idx], float(-pos[2])
            start = min(start, pos[2]) - 0.00002
        return "", "", None

    return hit


def probes(box, timber, harbour=False, joinery=None):
    """Test the clear panes plus bars and masonry on both sides of the opening."""
    x, z, w, h = box
    n = 2 if harbour else max(1, round(w / 0.546)) if timber else 3
    if joinery:
        n = joinery[0]
    lo = x - w / 2
    for i in range(n):
        u = lo + (i + 0.5) * w / n
        samples = (
            (0.17, 0.49, 0.83)
            if harbour
            else (0.35, 0.805)
            if timber
            else (0.125, 0.375, 0.625, 0.875)
        )
        if joinery:
            samples = [(j + 0.5) / joinery[1] for j in range(joinery[1])]
        for frac in samples:
            v = z + frac * h
            yield "glass", u, v
            yield "void", u, v
    for i in range(1, n):
        u = lo + (0.033 + (w - 0.066) * i / n if timber else w * i / n)
        yield "frame", u, z + h * 0.38
    for side in (-1, 1):
        yield (
            "frame",
            x + side * (w * 0.5 - (0.033 if timber else 0.026)),
            z + h * 0.385,
        )
        yield "jamb", x + side * (w * 0.5 + 0.023), z + h * 0.386


def audit(path, out=None):
    start = perf_counter()
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["glb_sha256"] != sha256_file(path):
        raise ValueError("Window audit requires the export in its manifest")
    hit = collision_model(path)
    records = []
    defects = []
    counts = {}
    obstructions = []
    for data, offset in expected(path, meta):
        lot = data["design"]
        timber = lot.get("family") == "timber"
        harbour = lot.get("family") == "harbour"
        windows = [(j + 1, box) for j, row in enumerate(lot["floors"]) for box in row]
        if lot.get("attic"):
            windows.append((1, lot["attic"]))
        recorded = [a for a in data["windows"] if a["front"]]
        if len(recorded) != len(windows):
            raise ValueError(f"Opening count mismatch in {lot['id']}")
        pane = 0.136 if timber else 0.155
        for i, ((level, box), entry) in enumerate(zip(windows, recorded, strict=True)):
            x, z, w, h = box
            if (
                not np.allclose(
                    entry["center"], (x, pane, z + h * 0.5), atol=1e-5, rtol=0
                )
                or entry["width"] != w
                or entry["height"] != h
                or entry["layer"] != f"F{level}"
            ):
                raise ValueError(f"Opening differs from design in {lot['id']}")
            key = f"{lot['id']}.{level}.{i + 1}"
            before = len(defects)
            for role, u, v in probes(
                box, timber, harbour, lot.get("front", {}).get("joinery")
            ):
                node, mat, depth = hit(offset + u, v, role == "void")
                counts[role] = counts.get(role, 0) + 1
                if role == "glass":
                    first, material, distance = hit(offset + u, v, kerb=True)
                    if (
                        material != "Glazing"
                        or distance is None
                        or abs(distance - pane) > 0.0001
                    ):
                        obstructions.append(
                            dict(
                                id=key,
                                x=round(offset + u, 5),
                                z=round(v, 5),
                                node=first,
                                material=material,
                                depth=distance,
                            )
                        )
                    ok = (
                        mat == "Glazing"
                        and depth is not None
                        and abs(depth - pane) < 0.0001
                    )
                elif role == "void":
                    ok = depth is None
                elif role == "frame":
                    ok = (
                        mat == (lot["frame"] if harbour else "Ivory")
                        and depth is not None
                        and depth < pane
                    )
                else:
                    ok = depth is not None and depth < pane and mat != "Glazing"
                if not ok:
                    defects.append(
                        dict(
                            id=key,
                            x=round(offset + u, 5),
                            z=round(v, 5),
                            check=role,
                            node=node,
                            material=mat,
                            depth=depth,
                        )
                    )
            records.append(
                dict(
                    id=key,
                    lot=lot["id"],
                    floor=level,
                    box=box,
                    offset=offset,
                    failures=len(defects) - before,
                )
            )
    report = dict(
        glb_sha256=meta["glb_sha256"],
        passed=bool(records) and not defects,
        seconds=round(perf_counter() - start, 4),
        windows=len(records),
        rays=counts,
        horizontal_sightlines=dict(
            total=counts.get("glass", 0),
            blocked=len(obstructions),
            first_hits=obstructions,
        ),
        elements=records,
        defects=defects,
    )
    if out:
        atomic_write_json(out, report)
    print(
        path,
        report["passed"],
        len(records),
        counts,
        len(defects),
        "failures",
        report["seconds"],
        flush=True,
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("glb", type=Path, nargs="+")
    ok = True
    for glb in p.parse_args().glb:
        ok &= audit(glb, glb.with_suffix(".windows.json"))["passed"]
    raise SystemExit(0 if ok else 1)
