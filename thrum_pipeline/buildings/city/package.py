"""Combine the compiler's local, static GLBs without duplicating image tiles."""

import json
import struct
from ...receipts import atomic_write_bytes, sha256_bytes
from ...verify.glb_audit import parse_glb_chunks


def encode(doc, data):
    doc["buffers"] = [dict(byteLength=len(data))]
    js = json.dumps(
        doc, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode()
    js += b" " * (-len(js) % 4)
    data += b"\x00" * (-len(data) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(js) + len(data), len(js), b"JSON")
        + js
        + struct.pack("<I4s", len(data), b"BIN\x00")
        + data
    )


def stats(doc):
    return dict(
        triangles=sum(
            doc["accessors"][p["indices"]]["count"] // 3
            for m in doc["meshes"]
            for p in m["primitives"]
        ),
        primitives=sum(len(m["primitives"]) for m in doc["meshes"]),
        nodes=len(doc["nodes"]),
        materials=len(doc["materials"]),
        images=len(doc.get("images", [])),
    )


def merge(entries, destination):
    """Only for static, non-interleaved output from the accompanying Blender exporter."""
    doc = {
        key: []
        for key in [
            "meshes",
            "nodes",
            "accessors",
            "bufferViews",
            "materials",
            "images",
            "textures",
            "samplers",
        ]
    }
    doc.update(
        scene=0,
        scenes=[dict(name="High street", nodes=[])],
        asset=dict(version="2.0", generator="Thrum terrace"),
    )
    data = bytearray()
    cache = {}

    def unique(key, value):
        k = key, json.dumps(value, sort_keys=True)
        if k not in cache:
            cache[k] = len(doc[key])
            doc[key].append(value)
        return cache[k]

    for path, offset in entries:
        source, blob = parse_glb_chunks(path)
        if notice := source["asset"].get("copyright"):
            old = doc["asset"].get("copyright", "").splitlines()
            if notice not in old:
                doc["asset"]["copyright"] = "\n".join(old + [notice])
        if any(
            source.get(k)
            for k in ("skins", "animations", "extensionsRequired", "extensionsUsed")
        ):
            raise ValueError(f"Unexpected GLB layout in {path}")
        samplers = [
            unique("samplers", sampler) for sampler in source.get("samplers", [])
        ]
        for tex in source.get("textures", []):
            if "sampler" in tex:
                tex["sampler"] = samplers[tex["sampler"]]
        image_views = {img["bufferView"] for img in source.get("images", [])}
        views = {}
        for i, v in enumerate(source["bufferViews"]):
            start = v.get("byteOffset", 0)
            raw = blob[start : start + v["byteLength"]]
            key = "tile", sha256_bytes(raw) if i in image_views else None
            if i in image_views and key in cache:
                views[i] = cache[key]
                continue
            views[i] = len(doc["bufferViews"])
            if i in image_views:
                cache[key] = views[i]
            data += b"\x00" * (-len(data) % 4)
            doc["bufferViews"].append({**v, "byteOffset": len(data)})
            data += raw
        images = [
            unique("images", {**im, "bufferView": views[im["bufferView"]]})
            for im in source.get("images", [])
        ]
        textures = [
            unique("textures", {**tex, "source": images[tex["source"]]})
            for tex in source.get("textures", [])
        ]
        materials = []
        for mat in source["materials"]:
            for slot in (
                mat.get("normalTexture"),
                mat.get("occlusionTexture"),
                mat.get("emissiveTexture"),
                mat["pbrMetallicRoughness"].get("metallicRoughnessTexture"),
                mat["pbrMetallicRoughness"].get("baseColorTexture"),
            ):
                if slot is not None:
                    slot["index"] = textures[slot["index"]]
            materials.append(unique("materials", mat))
        base = len(doc["accessors"])
        for accessor in source["accessors"]:
            doc["accessors"].append(
                {**accessor, "bufferView": views[accessor["bufferView"]]}
            )
        mesh_offset = len(doc["meshes"])
        for mesh in source["meshes"]:
            for p in mesh["primitives"]:
                p["material"] = materials[p["material"]]
                p["indices"] += base
                p["attributes"] = {a: k + base for a, k in p["attributes"].items()}
            doc["meshes"].append(mesh)
        idx = len(doc["nodes"])
        for node in source["nodes"]:
            if "children" in node or "matrix" in node:
                raise ValueError("Flat local lot expected")
            node["mesh"] += mesh_offset
            pos = node.setdefault("translation", [0, 0, 0])
            if isinstance(offset, dict):
                # Rotate an opposite pavement by half a turn around its local origin.
                # This path is for static, pre-batched cells with no existing rotations.
                if "rotation" in node:
                    raise ValueError("Expected unrotated cell nodes")
                if offset["opposite"]:
                    pos[0], pos[2] = -pos[0], -pos[2]
                    node["rotation"] = [0, 1, 0, 0]
                pos[0] += offset["x"]
                pos[2] -= offset["y"]
                node["name"] = offset["id"] + "." + node["name"]
            else:
                pos[0] += offset
            doc["nodes"].append(node)
        doc["scenes"][0]["nodes"].extend(idx + i for i in source["scenes"][0]["nodes"])
    if not doc["samplers"]:
        doc.pop("samplers")
    digest = atomic_write_bytes(destination, encode(doc, data))
    return dict(glb_sha256=digest, bytes=destination.stat().st_size, **stats(doc))
