"""Evaluate the actual embedded glTF normal image in its exported tangent frame."""

import json, sys, struct
import cv2, numpy as np
from observe import ROOT, CACHE, STEP, OFFSET
from relief_map import frame
from score import witness
from raster import interp, raster, sample
from base import unit


def embedded(path):
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + length])
    body = next(o for o in doc["nodes"] if o.get("name") == "Body")
    prim = doc["meshes"][body["mesh"]]["primitives"][0]
    normal = doc["materials"][prim["material"]]["normalTexture"]
    image = doc["images"][doc["textures"][normal["index"]]["source"]]
    view = doc["bufferViews"][image["bufferView"]]
    a = np.frombuffer(
        data, "u1", view["byteLength"], offset=28 + length + view.get("byteOffset", 0)
    )
    array = cv2.imdecode(a, cv2.IMREAD_COLOR)[:, :, ::-1].astype("f") / 127.5 - 1
    array[:, :, :2] *= normal.get("scale", 1.0)
    return array


def audit(n):
    out = CACHE / n
    folder = out / "reloaded"
    folder.mkdir(exist_ok=True)
    src = ROOT / ".cache/light87" / n
    before = embedded(src / "roundtrip.glb")
    after = embedded(out / "roundtrip.glb")
    # Repeat the loader on the final export. Its neutral profile is enabled.
    xyz, nrm, tan, uv, tri = frame(n, out, folder)
    if (out / "tri.bin").read_bytes() != (folder / "tri.bin").read_bytes():
        raise ValueError("Triangle order changed")
    a, b = [np.fromfile(p / "frame.bin", "<f4").reshape(-1, 12) for p in (out, folder)]
    # Blender can change a rounded tangent component by one 1e-4 quantum.
    # Require identical position, normal, chirality and UV streams.
    np.testing.assert_array_equal(a[:, np.r_[0:6, 9:12]], b[:, np.r_[0:6, 9:12]])
    np.testing.assert_allclose(a[:, 6:9], b[:, 6:9], rtol=0, atol=0.0002)
    hit, b, _ = raster(
        xyz * [1 / STEP, -1 / STEP, 1] + [*list(OFFSET / STEP), 0], tri, 850, 1130
    )
    d = np.load(out / "trial.npz")
    ctrl = d["control"]
    m = (d["weight"] > 0.68) & (hit >= 0)

    def at(a):
        return interp(a, tri, hit[m], b[m])

    normal = unit(at(nrm))
    tangent = at(tan)
    t = unit(tangent[:, :3] - normal * (tangent[:, :3] * normal).sum(1, keepdims=True))
    bit = np.cross(normal, t) * np.sign(tangent[:, 3:])

    def shade(img):
        ns = sample(img, at(uv) * img.shape[0] - 0.5)
        return unit(ns[:, 0:1] * t + ns[:, 1:2] * bit + ns[:, 2:] * normal)

    result = {}
    for side in ("left45", "right45"):
        ref, overlap = witness(n, side, ctrl)
        valid = overlap[m]
        result[side] = {}
        for key, p in [
            ("control", shade(before)),
            ("export", shade(after)),
            ("ideal", d["direction"][m]),
        ]:
            angles = np.degrees(
                np.arccos(np.clip((p[valid] * ref[m][valid]).sum(1), -1, 1))
            )
            result[side][key] = [
                round(float(a), 3) for a in (np.mean(angles), np.percentile(angles, 95))
            ]
    (out / "reloaded.json").write_text(json.dumps(result, indent=2))
    print(n, result, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        audit(n)
