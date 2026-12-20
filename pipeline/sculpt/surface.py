"""An unrigged surface and the small, uncompressed GLB subset used for review."""

from dataclasses import dataclass
import json
import struct
import numpy as np
from scipy import sparse
from depth.rays import face_geometry


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


@dataclass
class Surface:
    xyz: np.ndarray
    faces: np.ndarray
    prior: (
        np.ndarray
    )  # per vertex. Zero for no explicit constraint, otherwise a recipe part ID

    def __post_init__(self):
        if (
            self.xyz.ndim != 2
            or self.xyz.shape[1] != 3
            or not np.isfinite(self.xyz).all()
            or self.faces.ndim != 2
            or self.faces.shape[1] != 3
            or not self.faces.size
            or self.faces.dtype.kind not in "ui"
            or self.faces.min() < 0
            or self.faces.max() >= len(self.xyz)
            or self.prior.shape != (len(self.xyz),)
            or not np.isfinite(self.prior).all()
        ):
            raise ValueError("Invalid surface")

    def axes(self):
        n, area = face_geometry(self.xyz, self.faces)
        return unit(
            np.column_stack(
                [
                    np.bincount(
                        self.faces.ravel(),
                        (a * area).repeat(3),
                        minlength=len(self.xyz),
                    )
                    for a in n.T
                ]
            )
        )

    def adjacency(self):
        i, j = self.faces.ravel(), np.roll(self.faces, -1, axis=1).ravel()
        a = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(len(self.xyz),) * 2)
        return a + a.T

    def topology(self):
        a = self.adjacency()
        return dict(
            vertices=len(self.xyz),
            triangles=len(self.faces),
            components=int(sparse.csgraph.connected_components(a, return_labels=False)),
            boundaryEdges=int((a.data == 1).sum() // 2),
            nonmanifoldEdges=int((a.data > 2).sum() // 2),
        )

    def export(self, path, support):
        """Positions in metres, custom scalar fields retained by Three's GLTFLoader."""
        blob = bytearray()
        views, access = [], []

        def write(array, kind="SCALAR", dtype="<f4"):
            a = np.ascontiguousarray(array, dtype=dtype)
            views.append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes))
            blob.extend(a.tobytes())
            access.append(
                dict(
                    bufferView=len(views) - 1,
                    count=len(a),
                    type=kind,
                    componentType=5125 if dtype == "<u4" else 5126,
                )
            )
            return len(access) - 1

        attrs = dict(
            POSITION=write(self.xyz, "VEC3"),
            NORMAL=write(self.axes(), "VEC3"),
            _SUPPORT=write(support),
            _PRIOR=write(self.prior),
        )
        points = self.xyz.astype("f")
        access[0].update(min=points.min(0).tolist(), max=points.max(0).tolist())
        prim = dict(attributes=attrs, indices=write(self.faces.ravel(), dtype="<u4"))
        doc = dict(
            asset=dict(version="2.0", generator="Thrum rough sculpt"),
            scene=0,
            scenes=[dict(nodes=[0])],
            nodes=[dict(mesh=0)],
            meshes=[dict(primitives=[prim])],
            buffers=[dict(byteLength=len(blob))],
            bufferViews=views,
            accessors=access,
        )
        header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
        header += b" " * (-len(header) % 4)
        path.write_bytes(
            struct.pack(
                "<4sIII4s",
                b"glTF",
                2,
                28 + len(header) + len(blob),
                len(header),
                b"JSON",
            )
            + header
            + struct.pack("<I4s", len(blob), b"BIN\0")
            + blob
        )

    @classmethod
    def reload(cls, path):
        data = path.read_bytes()
        magic, version, length, size, kind = struct.unpack_from("<4sIII4s", data)
        if (magic, version, length, kind) != (b"glTF", 2, len(data), b"JSON") or (
            struct.unpack_from("<I4s", data, 20 + size)
            != (len(data) - 28 - size, b"BIN\0")
        ):
            raise ValueError("Invalid GLB chunks")
        doc = json.loads(data[20 : 20 + size])
        prim = doc["meshes"][0]["primitives"][0]

        def read(name):
            i = prim["indices"] if name == "indices" else prim["attributes"][name]
            a = doc["accessors"][i]
            view = doc["bufferViews"][a["bufferView"]]
            n = {"SCALAR": 1, "VEC3": 3}[a["type"]]
            arr = np.frombuffer(
                data,
                {5125: "<u4", 5126: "<f4"}[a["componentType"]],
                count=n * a["count"],
                offset=28 + size + view["byteOffset"],
            )
            return arr if n == 1 else arr.reshape(-1, n)

        mesh = cls(
            read("POSITION").astype(float),
            read("indices").astype(int).reshape(-1, 3),
            read("_PRIOR"),
        )
        if not np.allclose(mesh.axes(), read("NORMAL"), atol=0.002):
            raise ValueError("Exported normals disagree with geometry")
        return mesh, read("_SUPPORT")
