"""Repair missing corner tangents on tiny bevels in Blender's embedded GLB."""

import numpy as np

from ..receipts import atomic_write_bytes
from ..verify.glb_audit import parse_glb_chunks, _read_accessor


def restore_tangents(path):
    doc, blob = parse_glb_chunks(path)
    buf = bytearray(blob)
    repaired = triangles = 0
    for mesh in doc["meshes"]:
        for primitive in mesh["primitives"]:
            attrs = primitive["attributes"]
            triangles += doc["accessors"][primitive["indices"]]["count"] // 3
            accessor = doc["accessors"][attrs["TANGENT"]]
            view = doc["bufferViews"][accessor["bufferView"]]
            if accessor["componentType"] != 5126 or view.get("byteStride", 16) != 16:
                raise ValueError("Expected packed float tangent vectors")
            offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            tangents = np.frombuffer(buf, "<f4", 4 * accessor["count"], offset).reshape(
                -1, 4
            )
            missing = np.where(np.linalg.norm(tangents[:, :3], axis=1) < 1e-6)[0]
            if not len(missing):
                continue
            indices = (
                _read_accessor(doc, blob, primitive["indices"])
                .astype(int)
                .reshape(-1, 3)
            )
            positions, normals, uv = [
                _read_accessor(doc, blob, attrs[k])
                for k in ("POSITION", "NORMAL", "TEXCOORD_0")
            ]
            for i in missing:
                # Use the UV derivative on an adjacent triangle, projected onto this corner.
                for tri in indices[(indices == i).any(axis=1)]:
                    a, b, c = tri
                    duv = uv[[b, c]] - uv[a]
                    if abs(np.linalg.det(duv)) < 1e-14:
                        continue
                    u, v = np.linalg.solve(duv, positions[[b, c]] - positions[a])
                    n = normals[i]
                    t = u - np.dot(u, n) * n
                    if np.linalg.norm(t) > 1e-7:
                        tangents[i, :3] = t / np.linalg.norm(t)
                        tangents[i, 3] = -1 if np.dot(np.cross(n, t), v) < 0 else 1
                        repaired += 1
                        break
                else:
                    raise ValueError(f"No valid tangent basis in {mesh['name']} at {i}")
    if repaired:
        raw = path.read_bytes()
        if not raw.endswith(blob):
            raise ValueError("Expected final BIN chunk")
        atomic_write_bytes(path, raw[: -len(blob)] + buf)
    return dict(triangles=triangles, restored_tangents=repaired)
