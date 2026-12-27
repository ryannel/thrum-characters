"""Adapt an inspected portable building to Thrum levels and separate, hinged actors."""

from collections import defaultdict
from copy import deepcopy
from io import BytesIO
from math import sin, cos, pi, atan2
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
from ..verify.glb_audit import parse_glb_chunks
from ..buildings.city.cell import Buffer, triangles
from ..receipts import atomic_write_json, sha256_file
from .capture import read


def mapped(xyz):
    x, y, z = xyz
    return [x, z, -y]


def block_aligned(raw, kind, normal=False):
    """Keep the original UV domain. Only the engine copy needs four-texel compression blocks."""
    import cv2

    with Image.open(BytesIO(raw)) as im:
        w, h = im.size
    if w % 4 == 0 and h % 4 == 0:
        return raw, None
    target = tuple((d + 3) // 4 * 4 for d in (w, h))
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    img = cv2.resize(img, target, interpolation=cv2.INTER_CUBIC)
    if normal:
        vec = img[:, :, :3].astype("f") / 127.5 - 1
        scale = np.maximum(1e-6, np.linalg.norm(vec, axis=2, keepdims=True))
        img[:, :, :3] = np.rint((1 + vec / scale) * 127.5).astype("uint8")
    fmt = ".jpg" if kind == "image/jpeg" else ".png"
    ok, new = cv2.imencode(
        fmt, img, [cv2.IMWRITE_JPEG_QUALITY, 97] if fmt == ".jpg" else []
    )
    if not ok:
        raise ValueError("Material block alignment failed")
    return new.tobytes(), dict(original=[w, h], aligned=list(target), normal=normal)


def table(source, blob, b, slots):
    """Prune unused resources, particularly the room atlases on each leaf."""
    doc = b.doc
    doc["asset"] = deepcopy(source["asset"])
    doc["asset"]["generator"] = "Thrum • level adapter"
    doc.update(materials=[], textures=[], images=[], samplers=[])
    mapping = {}
    normal_views = {
        source["textures"][m["normalTexture"]["index"]]["source"]
        for m in source["materials"]
        if "normalTexture" in m
    }
    b.conversions = []

    def take(name, index):
        if (name, index) in mapping:
            return mapping[name, index]
        data = deepcopy(source[name][index])
        if name == "materials":
            pbr = data["pbrMetallicRoughness"]
            if data.get("alphaMode") == "BLEND":
                if data.get("name") != "Glazing":
                    raise ValueError(
                        "Choose a supported fallback for " + data.get("name", "unknown")
                    )
                # The engine alpha-tests BLEND. Make the same choice explicit and
                # preserve the pane triangles to keep the true solid and depth model.
                data.update(alphaMode="MASK", alphaCutoff=0.5)
            for spec in (
                data.get("normalTexture"),
                data.get("occlusionTexture"),
                data.get("emissiveTexture"),
                pbr.get("baseColorTexture"),
                pbr.get("metallicRoughnessTexture"),
            ):
                if spec is not None:
                    spec["index"] = take("textures", spec["index"])
        elif name == "textures":
            data["source"] = take("images", data["source"])
            if "sampler" in data:
                data["sampler"] = take("samplers", data["sampler"])
        elif name == "images":
            view = source["bufferViews"][data["bufferView"]]
            off = view.get("byteOffset", 0)
            raw, record = block_aligned(
                blob[off : off + view["byteLength"]],
                data["mimeType"],
                index in normal_views,
            )
            if record:
                b.conversions.append(dict(image=index, **record))
            data["bufferView"] = b.push(raw)
        i = len(doc[name])
        doc[name].append(data)
        mapping[name, index] = i
        return i

    result = {i: take("materials", i) for i in sorted(slots)}
    for k in ("textures", "images", "samplers"):
        if not doc[k]:
            del doc[k]
    return result


def component(source, blob, parts, matrix=None, shift=None):
    b = Buffer()
    material = table(
        source, blob, b, {m for entries in parts.values() for m, _, _ in entries}
    )
    for name, entries in parts.items():
        prim = []
        for m, attrs, indices in entries:
            values = {}
            for key, arr in attrs.items():
                target = arr
                if matrix is not None:
                    if key == "POSITION":
                        target = (arr - shift) @ matrix
                    elif key in ("NORMAL", "TANGENT"):
                        target = arr.copy()
                        target[:, :3] = arr[:, :3] @ matrix
                values[key] = b.accessor(target, key == "POSITION")
            prim.append(
                dict(
                    attributes=values,
                    indices=b.accessor(indices.reshape(-1)),
                    material=material[m],
                )
            )
        append(b.doc, dict(mesh=len(b.doc["meshes"]), name=name))
        b.doc["meshes"].append(dict(name=name, primitives=prim))
    return b


def append(doc, node):
    doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
    doc["nodes"].append(node)


def leaf(source, blob, name, parts, meta):
    """Local door faces -Z with its hinge on the left. Origin at the base centre."""
    hinge = np.array(mapped(meta["origin"]))
    vertices = np.vstack([a["POSITION"] for _, a, _ in parts])
    centre = (vertices.max(0) + vertices.min(0)) / 2
    dim = int(np.argmax(np.abs((centre - hinge)[[0, 2]]))) * 2
    dx = np.zeros(3)
    dx[dim] = np.sign(centre[dim] - hinge[dim])
    dy = np.array([0, 1, 0])
    dz = np.cross(dx, dy)
    yaw = float(atan2(-dx[2], dx[0]))
    basis = np.stack([dx, dy, dz], axis=1)
    local = (vertices - hinge) @ basis
    lo, hi = local.min(0), local.max(0)
    width = round(float(hi[0] + max(0, lo[0])), 5)
    origin = hinge + dx * width * 0.5
    b = component(source, blob, {name: parts}, basis, origin)
    record = dict(
        hinge=hinge.tolist(),
        at=origin.tolist(),
        yaw_radians=yaw,
        size_m=[width, round(float(hi[1]), 5), round(float(hi[2] - lo[2]), 5)],
        role=meta["role"],
        level=meta["level"],
        swing_degrees=meta["degrees"],
        clear_m=meta["clear_width"],
    )
    return b, record


def emit(folder: Path, target: Path):
    meta = read(folder / "building.json")
    path = folder / "building.glb"
    if meta["glb_sha256"] != sha256_file(path):
        raise ValueError("Cannot adapt a stale building")
    doc, blob = parse_glb_chunks(path)
    if doc.get("extensionsRequired") or doc.get("skins") or doc.get("animations"):
        raise ValueError(
            "This level adapter expects a static terrace with separate door nodes"
        )
    root = target / "assets"
    aid = meta["id"]
    level_path = root / (aid + ".level.glb")
    parts = defaultdict(list)
    for name, m, attrs, ix in triangles(doc, blob):
        parts[name].append((m, attrs, ix))
    static = component(
        doc, blob, {k: v for k, v in parts.items() if k not in meta["doors"]}
    )
    level = static.doc
    doors = []
    models = {}
    for i, (name, meta_door) in enumerate(sorted(meta["doors"].items())):
        mesh, rec = leaf(doc, blob, name, parts[name], meta_door)
        mark = f"Door{i:02d}"
        yaw = rec["yaw_radians"] * 0.5
        append(
            level,
            dict(
                name=mark,
                translation=rec["at"],
                rotation=[0.0, sin(yaw), 0.0, cos(yaw)],
            ),
        )
        file = f"{aid}_parts/leaf{i:02d}.glb"
        models[file] = mesh.save(root / file)
        doors.append(dict(name=name, mark=mark, model=file, **rec))
    points = []
    for i, lamp in enumerate(meta["lights"]):
        intensity = float(min(360, max(25, lamp["energy"] * 5.2)))
        name = f"Lamp{i:03d}"
        points.append(
            dict(
                name=name,
                type="point",
                color=[1.0, 0.729, 0.47],
                intensity=intensity,
                range=4.3,
            )
        )
        append(
            level,
            dict(
                name=name,
                translation=mapped(lamp["position"]),
                extensions={"KHR_lights_punctual": dict(light=i)},
            ),
        )
    if points:
        level.update(
            extensionsUsed=["KHR_lights_punctual"],
            extensions={"KHR_lights_punctual": dict(lights=points)},
        )
    for i, room in enumerate(meta["rooms"]):
        append(level, dict(name=f"Room{i:02d}", translation=mapped(room["target"])))
    w = meta["design"]["width"]
    from ..buildings.city.plan import Plan

    p = Plan(meta["design"], 0, meta["mode"])
    append(level, dict(name="Start", translation=[p.shop_entry, 0.0, 2.7]))
    camera_at = [w * 0.5, meta["height"] * 0.51, 1.77 * meta["height"]]
    level["cameras"] = [
        dict(
            name="Front",
            type="perspective",
            perspective=dict(yfov=pi * 0.269, znear=0.03, zfar=260),
        )
    ]
    append(level, dict(name="Front", camera=0, translation=camera_at))
    info = static.save(level_path)
    total = info["triangles"] + sum(m["triangles"] for m in models.values())
    if total != meta["triangles"]:
        raise ValueError("Triangle loss during engine adaptation")
    result = dict(
        source=meta["glb_sha256"],
        level=level_path.name,
        geometry=info,
        doors=doors,
        models=models,
        aligned=static.conversions,
        marks={f"Room{i:02d}": r["name"] for i, r in enumerate(meta["rooms"])},
        lights=len(points),
        units="metres, +Y up, +Z toward street",
        glazing="Alpha mask. See through, without a blended glass reflection. The pane mesh remains.",
        note="A level draws the structure. Spawn each leaf on its centre mark with its yaw, a standing box and a Door3d. Game code drives motion.",
    )
    atomic_write_json(target / "scene.json", result)
    return result


def cook(executable: Path, directory: Path, store: Path, report: Path, final=False):
    cmd = [
        str(executable.resolve()),
        "cook",
        str(directory.resolve()),
        str(store.resolve()),
        "--json",
    ]
    if final:
        cmd.append("--final")
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        result = json.loads(r.stdout)
    except ValueError as exc:
        raise RuntimeError(f"Thrum did not return JSON: {r.stderr[-640:]}") from exc
    atomic_write_json(report, result)
    if (
        r.returncode
        or result.get("failed")
        or result.get("refused")
        or result.get("status") != "success"
        or "published" not in result
    ):
        raise ValueError(f"Engine cook incomplete. See {report}.")
    # A cached success omits a new publication. Confirm the active generation
    # even on a warm build instead of silently accepting an empty store.
    active = subprocess.run(
        [cmd[0], "read-publication", cmd[3]],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.split()
    if len(active) != 3 or int(active[0]) < 1 or int(active[2]) < 1:
        raise ValueError(f"No active Thrum products in {store}")
    info = dict(generation=int(active[0]), manifest=active[1])
    if result["published"] is not None and result["published"] != info:
        raise ValueError(f"Active Thrum publication changed in {store}")
    result["active"] = dict(**info, products=int(active[2]))
    result["updated"] = result["published"] is not None
    atomic_write_json(report, result)
    return result


def audit(folder: Path, portable: Path):
    """Measure the reconstructed shut pose and every unchanged solid after independent GLB reads."""
    root = folder / "assets"
    scene = read(folder / "scene.json")
    level, blob = parse_glb_chunks(root / scene["level"])
    source, raw = parse_glb_chunks(portable / "building.glb")
    actual = {}
    compared = 0
    worst = 0.0
    failures = []
    marks = {n["name"]: n for n in level["nodes"] if "mesh" not in n}

    def inspect(doc, blob, mark=None):
        for name, slot, attrs, idx in triangles(
            {**doc, "nodes": [n for n in doc["nodes"] if "mesh" in n]}, blob
        ):
            v = attrs["POSITION"]
            if mark:
                a = marks[mark]
                _, y, _, w = a["rotation"]
                rot = np.array(
                    [
                        [1 - 2 * y * y, 0, 2 * y * w],
                        [0, 1, 0],
                        [-2 * y * w, 0, 1 - 2 * y * y],
                    ]
                )
                v = v @ rot.T + np.array(a["translation"])
            actual.setdefault(name, []).append((v, idx, doc["materials"][slot]["name"]))

    inspect(level, blob)
    for door in scene["doors"]:
        inspect(*parse_glb_chunks(root / door["model"]), door["mark"])
    count = 0
    for name, m, attrs, indices in triangles(source, raw):
        if not actual.get(name):
            failures.append("No instance of " + name)
            continue
        v, got, material = actual[name].pop(0)
        if (
            not np.array_equal(indices, got)
            or material != source["materials"][m]["name"]
            or v.shape != attrs["POSITION"].shape
        ):
            failures.append("Primitive changed in " + name)
            continue
        count += len(indices)
        compared += len(v)
        worst = max(worst, float(np.max(np.abs(v - attrs["POSITION"]))))
    if any(actual.values()):
        failures.append("Extra engine meshes")
    if worst > 1e-5:
        failures.append("Door placement differs by over ten micrometres")
    if count != read(portable / "building.json")["triangles"]:
        failures.append("Triangle count mismatch")
    if any(k not in marks for k in ["Start", "Front", *scene["marks"]]):
        failures.append("Missing marker")
    if (
        len(
            [
                n
                for n in marks.values()
                if n.get("extensions", {}).get("KHR_lights_punctual")
            ]
        )
        != scene["lights"]
    ):
        failures.append("Lost light")
    return dict(
        passed=not failures,
        failures=failures,
        vertices=compared,
        triangles=count,
        max_error_m=worst,
        doors=len(scene["doors"]),
        rooms=len(scene["marks"]),
        lights=scene["lights"],
    )
