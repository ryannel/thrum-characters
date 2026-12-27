"""Bake static street exteriors into material batches without changing their triangles."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from ...receipts import atomic_write_bytes, atomic_write_json, sha256_file
from ...verify.glb_audit import parse_glb_chunks, _read_accessor
from .package import encode, stats
from .credits import fields


def read_lots(directory):
    manifest = json.loads((directory / "street.json").read_text())
    path = directory / "street.glb"
    if sha256_file(path) != manifest["glb_sha256"]:
        raise ValueError("Street manifest and export disagree")
    if any(lot["mode"] == "full" for lot in manifest["lots"]):
        raise ValueError(
            "Build static batches from shells only. Keep working hinges separate."
        )
    doc, blob = parse_glb_chunks(path)
    return manifest, doc, blob


def triangles(doc, blob):
    for node in doc["nodes"]:
        if node.keys() - {"mesh", "translation", "name", "extras"}:
            raise ValueError("Expected static nodes with only a local translation")
        offset = np.array(node.get("translation", [0, 0, 0]), np.float32)
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            attributes = {
                name: _read_accessor(doc, blob, k).astype(np.float32)
                for name, k in primitive["attributes"].items()
            }
            attributes["POSITION"] += offset
            indices = (
                _read_accessor(doc, blob, primitive["indices"])
                .reshape(-1, 3)
                .astype(np.uint32)
            )
            yield node["name"], primitive["material"], attributes, indices


class Buffer:
    def __init__(self):
        self.data = bytearray()
        self.doc = dict(
            asset=dict(version="2.0", generator="Thrum block packaging"),
            scene=0,
            scenes=[dict(nodes=[])],
            meshes=[],
            nodes=[],
            accessors=[],
            bufferViews=[],
        )

    def push(self, raw):
        self.data += b"\x00" * (-len(self.data) % 4)
        views = self.doc["bufferViews"]
        views.append(dict(buffer=0, byteOffset=len(self.data), byteLength=len(raw)))
        self.data.extend(raw)
        return len(views) - 1

    def accessor(self, arr, bounds=False):
        items = self.doc["accessors"]
        if arr.ndim == 1:
            fmt = "SCALAR"
            dtype, component = ("<u2", 5123) if arr.max() < 65535 else ("<u4", 5125)
        else:
            fmt = "VEC" + str(arr.shape[1])
            dtype, component = "<f4", 5126
        packed = arr.astype(dtype, copy=False)
        item = dict(
            type=fmt,
            componentType=component,
            count=len(arr),
            bufferView=self.push(packed.tobytes()),
        )
        self.doc["bufferViews"][item["bufferView"]]["target"] = (
            34963 if arr.ndim == 1 else 34962
        )
        if bounds:
            item.update(min=packed.min(0).tolist(), max=packed.max(0).tolist())
        items.append(item)
        return len(items) - 1

    def mesh(self, name, mat, attrs, indices):
        doc = self.doc
        prim = dict(
            material=mat,
            indices=self.accessor(indices.reshape(-1)),
            attributes={k: self.accessor(v, k == "POSITION") for k, v in attrs.items()},
        )
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append(dict(name=name, mesh=len(doc["meshes"])))
        doc["meshes"].append(dict(name=name, primitives=[prim]))

    def save(self, path):
        digest = atomic_write_bytes(path, encode(self.doc, self.data))
        return dict(glb_sha256=digest, bytes=path.stat().st_size, **stats(self.doc))


def batch(directory):
    t = perf_counter()
    manifest, source, blob = read_lots(directory)
    b = Buffer()
    if notice := source["asset"].get("copyright"):
        b.doc["asset"]["copyright"] = notice
    for k in ("samplers", "images", "textures", "materials"):
        b.doc[k] = source[k]
    for image in b.doc["images"]:
        v = source["bufferViews"][image["bufferView"]]
        start = v["byteOffset"]
        image["bufferView"] = b.push(blob[start : start + v["byteLength"]])
    groups = {}
    for name, m, attrs, ix in triangles(source, blob):
        mat = source["materials"][m]
        # Keep the transparent surfaces separable by lot for per-object depth sorting.
        key = (m, name.split(".")[0] if mat.get("alphaMode") == "BLEND" else "Block")
        if "normalTexture" not in mat:
            attrs.pop("TANGENT")
        if "baseColorTexture" not in mat["pbrMetallicRoughness"]:
            attrs.pop("TEXCOORD_0")
        pool, faces, n = groups.get(key, ({k: [] for k in attrs}, [], 0))
        faces.append(ix + n)
        for k, v in attrs.items():
            pool[k].append(v)
        groups[key] = (pool, faces, n + len(attrs["POSITION"]))
    for (m, key), (attrs, ix, _) in groups.items():
        name = key + "." + source["materials"][m]["name"]
        b.mesh(
            name,
            m,
            {k: np.concatenate(v) for k, v in attrs.items()},
            np.concatenate(ix),
        )
    result = b.save(directory / "block.glb")
    result.update(
        seconds=round(perf_counter() - t, 4),
        source=manifest["glb_sha256"],
        length=manifest["length"],
        lots=manifest["lots"],
        family=manifest.get("family", "terrace"),
        **({"kit": manifest["kit"]} if manifest.get("kit") else {}),
        **({"quay": True} if manifest.get("quay") else {}),
        **fields(manifest),
    )
    if result["triangles"] != manifest["triangles"]:
        raise ValueError("Triangle loss during batching")
    atomic_write_json(directory / "block.json", result)
    print({k: v for k, v in result.items() if k != "lots"})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    batch(p.parse_args().directory)
