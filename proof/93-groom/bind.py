"""Read back neutral profile plus head/neck weights from Blender's sparse GLB."""

import json, sys
import numpy as np
from rig import binding_body, source, anchors, SPEECH
import struct


class Rig:
    def __init__(self, path):
        self.raw = path.read_bytes()
        s = struct.unpack_from("<I", self.raw, 12)[0]
        self.offset = 28 + s
        self.doc = json.loads(self.raw[20 : 20 + s])
        n = next(n for n in self.doc["nodes"] if n["name"] == "Body")
        self.bones = [
            self.doc["nodes"][i]["name"] for i in self.doc["skins"][n["skin"]]["joints"]
        ]
        self.m = self.doc["meshes"][n["mesh"]]
        self.p = self.m["primitives"][0]
        self.attr = self.p["attributes"]
        self.labels = self.m["extras"]["targetNames"]

    def values(self, src, count, n, ctype):
        view = self.doc["bufferViews"][src["bufferView"]]
        if "byteStride" in view:
            raise ValueError("Interleaved attributes")
        dtype = {5121: "B", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[ctype]
        return np.frombuffer(
            self.raw,
            dtype,
            offset=self.offset + src.get("byteOffset", 0) + view.get("byteOffset", 0),
            count=count * n,
        ).reshape(count, n)

    def array(self, k):
        opt = self.doc["accessors"][k]
        count = opt["count"]
        n = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "VEC2": 2, "MAT4": 16}[opt["type"]]
        t = opt["componentType"]
        if "bufferView" in opt:
            a = self.values(opt, count, n, t)
        else:
            a = np.zeros((count, n), "f")
        if "sparse" in opt:
            sp = opt["sparse"]
            idx = sp["indices"]
            i = self.values(idx, sp["count"], 1, idx["componentType"]).ravel()
            a = a.copy()
            a[i] = self.values(sp["values"], sp["count"], n, t)
        if opt.get("normalized"):
            raise ValueError("Normalized weights")
        return a

    def delta(self, k):
        return 1000 * self.array(self.p["targets"][self.labels.index(k)]["POSITION"])

    def skin(self):
        return 1000 * self.array(self.attr["POSITION"]) + self.delta("Profile")

    def influence(self, indices, weights):
        j = self.array(self.attr["JOINTS_0"])[indices]
        w = self.array(self.attr["WEIGHTS_0"])[indices] * weights[..., None]
        return {
            bone: ((j == i) * w).sum((1, 2))
            for i, bone in enumerate(self.bones)
            if ((j == i) * w).max() > 0
        }


if __name__ == "__main__":
    for n in sys.argv[1:]:
        data = binding_body(n)
        style = n
        g, tri, info = source(style)
        root, nor, faces, weights, metrics = anchors(data, tri, g["bary"])
        r = Rig(SPEECH / n / "roundtrip.glb")
        print(
            n,
            {
                k: round(float(v.max()), 4)
                for k, v in r.influence(faces, weights).items()
            },
            flush=True,
        )
        for k in r.labels:
            d = r.delta(k)[faces]
            if abs(d).max() > 0.001:
                print("  ", k, np.linalg.norm(d, axis=2).max())
