"""Source cages and automatic landmark transfer for the independent body test.

All calculations before Blender installation are right handed, metres, +Y up, +Z
forward. Native guide joints are used for registration only, never native skins.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from thrum_pipeline.body import mpfb_space

CACHE = ROOT / ".cache/sculpt98/library"
OUT = ROOT / "workspace/m0-anatomy/body"
UP = OUT / "upstream"
SOMA = "https://huggingface.co/nvidia/SOMA-X/resolve/75acbe89a5082d2d36f1150bde8fb7d7b8d77f42/"
CANDIDATES = ("mhr", "soma", "studio", "hm08")
HEIGHT = {"small": 1.64, "large": 1.85}
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
SIDES = {"Left": 1, "Right": -1}
Y_TO_Z = np.asarray([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)


def verify(fetch=False):
    """Verify every file, including the target deltas read by mpfb_space."""
    UP.mkdir(exist_ok=True, parents=True)
    pinned = json.loads((HERE / "inputs.json").read_text())
    for name, digest in pinned.items():
        path = ROOT / name
        if not path.exists() and path.parent == UP and fetch and os.getenv("THRUM_OFFLINE") != "1":
            source = "LICENSE" if path.name == "SOMA_LICENSE.txt" else path.name
            data = subprocess.check_output(
                ["curl", "-fsSL", "--max-time", "180", SOMA + source]
            )
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"{name} download changed")
            path.write_bytes(data)
        with path.open("rb") as stream:
            h = sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError(f"{name} failed SHA-256")
    with zipfile.ZipFile(CACHE / "mhr-assets-v1-common.zip") as archive:
        (UP / "MHR_LICENSE.txt").write_bytes(archive.read("LICENSE.txt"))
    (UP / "MPFB_CC0.txt").write_bytes((ROOT / "templates/LICENSE.ASSETS.md").read_bytes())
    # The bundle's CC0 statement is in README. Its separate License block
    # describes an unrelated Rain Rig, which never enters these studies.
    import bpy
    with bpy.data.libraries.load(str(CACHE / "human-base.blend"), link=False) as (_, dst):
        dst.texts = ["README"]
    notice = dst.texts[0]
    (UP / "Blender_Studio_README.txt").write_text(notice.as_string())
    bpy.data.texts.remove(notice)
    print(f"Verified {len(pinned)} inputs", flush=True)


@dataclass
class Source:
    candidate: str
    build: str
    v: np.ndarray
    polygons: list
    uv: np.ndarray  # loop order, not vertex order
    landmarks: dict
    settings: dict

    @property
    def name(self):
        return f"{self.candidate}_{self.build}"

    @property
    def h(self):
        return HEIGHT[self.build]


def unit_height(v, j, height):
    ground = np.array([0, v[:, 1].min(), 0])
    scale = height / np.ptp(v[:, 1])
    return (v - ground) * scale, {k: (p - ground) * scale for k, p in j.items()}


def transfer(original, moved, landmarks):
    """Local moving least-squares transfer of interior points across matching cages."""
    tree = cKDTree(original)
    result = {}
    iq = np.eye(3)
    for key, x in landmarks.items():
        # A finger joint should only see its own shaft. Blend more widely for axial sites.
        finger = "Hand" in key and not key.endswith("Hand")
        k, radius = (20, 0.006) if finger else (128, 0.032)
        d, i = tree.query(x, k)
        sigma = max(radius, d[0] * 0.7)
        w = np.exp(-0.5 * (d / sigma) ** 2)
        w /= w.sum()
        a, b = original[i], moved[i]
        ca, cb = w @ a, w @ b
        u, _, vt = np.linalg.svd((a - ca).T @ ((b - cb) * w[:, None]))
        reflection = iq.copy()
        reflection[2, 2] = np.linalg.det(u @ vt)
        result[key] = cb + (x - ca) @ (u @ reflection @ vt)
    return result


def mhr(build):
    # The first 20 identity vectors change the body. The face and hand PCA
    # subspaces and all 72 expression offsets are deliberately at zero.
    coeff = [-1.25, 1.65, -0.5, 0.05, 0.55] if build == "small" else [-0.38, -1.15, 0.95, -0.45, -0.55]
    with np.load(CACHE / "mhr.npz") as data:
        base = data["base_shape"].astype(float) * 0.01
        v = base + np.einsum("i,ijk->jk", coeff, data["shape_vectors"][:len(coeff)]) * 0.01
        polygons = data["faces"].tolist()
        uv = data["texcoords"][data["texcoord_faces"]].reshape(-1, 2)
    with np.load(CACHE / "rig.npz") as rig:
        x = rig["inverse_bind_pose"]
        centers = Rotation.from_quat(x[:, 3:7]).inv().apply(-x[:, :3]) * 0.01
        native = dict(zip(rig["joint_names"], centers))
    mapping = {"Hips": "root", "Spine": "c_spine0", "Spine1": "c_spine1",
               "Spine2": "c_spine2", "Neck": "c_neck", "Head": "c_head"}
    for side in SIDES:
        prefix = side[0].lower() + "_"
        for target, key in zip(("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase"),
                               ("clavicle", "uparm", "lowarm", "wrist", "upleg", "lowleg", "foot", "ball")):
            mapping[side + target] = prefix + key
        for finger in FINGERS:
            for k, suffix in enumerate(("1", "2", "3", "_null"), 1):
                mapping[side + "Hand" + finger + str(k)] = prefix + finger.lower() + suffix
    j = transfer(base, v, {k: native[src] for k, src in mapping.items()})
    v, j = unit_height(v, j, HEIGHT[build])
    return Source("mhr", build, v, polygons, uv, j, {"identity": coeff, "lod": 0})


@lru_cache(maxsize=1)
def soma_guide():
    # Ignore all other meshes and animation. Only the matching 18,056-vertex
    # rest cage and its bind landmark centres enter the trial.
    with (UP / "SOMA_template_rig.usda").open() as f:
        def array(attr):
            return ast.literal_eval(next(line for line in f if f" {attr} = " in line).split(" = ")[1])
        matrices = np.asarray(array("bindTransforms"))
        names = [name.split("/")[-1] for name in array("joints")]
        indices = np.asarray(array("faceVertexIndices"))
        points = np.asarray(array("points")) * 0.01
    native = dict(zip(names, matrices[:, 3, :3] * 0.01))
    mapping = {"Hips": "Hips", "Spine": "Spine1", "Spine1": "Spine2",
               "Spine2": "Chest", "Neck": "Neck1", "Head": "Head"}
    for side in SIDES:
        for target, src in zip(("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase"),
                               ("Shoulder", "Arm", "ForeArm", "Hand", "Leg", "Shin", "Foot", "ToeBase")):
            mapping[side + target] = side + src
        for finger in FINGERS:
            base = side + "Hand" + finger
            for k in range(1, 5):
                suffix = "End" if k == 4 else str(k + int(finger != "Thumb"))
                mapping[base + str(k)] = base + suffix
    return points, indices, {k: native[src] for k, src in mapping.items()}


def soma(build):
    coeff = [-0.7, 1.2, -0.3, -0.4, -0.25, 0.3, -0.6, -0.6] if build == "small" else [
        1.45, -0.45, 0.6, 0.15, -0.05, -0.4, 0.5, 0.85
    ]
    guide, loops, landmarks = soma_guide()
    with np.load(CACHE / "SOMA_neutral.npz") as data:
        if not np.array_equal(loops, data["face_vert_indices"]):
            raise ValueError("SOMA registration changed")
        v = data["mean"].astype(float)
        weights = np.sqrt(data["eigenvalues"][:len(coeff)]) * coeff
        v += (weights @ data["shapedirs"][:len(coeff)]).reshape(-1, 3)
        v *= 0.01
        polygons = loops.reshape(-1, 4).tolist()
        uv = data["uv_coord_st"][data["uv_indices_st"]]
    j = transfer(guide, v, landmarks)
    v, j = unit_height(v, j, HEIGHT[build])
    return Source("soma", build, v, polygons, uv, j, {"PCA_sigma": coeff, "uv": "st"})


# Centres measured from cross-sections of the two published Studio cages.
# Millimetres in grounded +Y-up space. No rig data or bone proxies imported.
STUDIO = {
    "small": [
        (0, 861, 2), (0, 937, 0), (0, 1050, 5), (0, 1167, -15), (0, 1355, -12), (0, 1447, 25),
        (22, 1320, 65), (162, 1307, -20), (237, 1060, -24), (340, 872, 18),
        (89, 850, 8), (108, 465, -9), (125, 68, -47), (144, 24, 94),
        [(337, 839, 66), (346, 812, 104), (353, 798, 126), (354, 788, 140)],
        [(391, 785, 93), (403, 753, 114), (406, 736, 126), (409, 720, 133)],
        [(389, 783, 64), (409, 746, 84), (414, 719, 96), (417, 698, 105)],
        [(385, 779, 43), (405, 744, 55), (409, 718, 66), (410, 694, 72)],
        [(380, 773, 24), (395, 745, 24), (402, 724, 26), (405, 704, 27)],
    ],
    "large": [
        (0, 900, 12), (0, 978, 12), (0, 1086, -5), (0, 1207, -23), (0, 1400, -14), (0, 1489, 22),
        (24, 1363, 73), (187, 1345, -20), (294, 1083, 0), (376, 886, 65),
        (92, 881, 18), (137, 462, -19), (177, 69, -65), (212, 25, 68),
        [(369, 855, 106), (368, 834, 148), (369, 818, 165), (369, 808, 176)],
        [(409, 808, 134), (420, 777, 155), (420, 762, 164), (419, 749, 168)],
        [(408, 805, 108), (431, 768, 126), (432, 745, 136), (431, 723, 145)],
        [(405, 805, 84), (428, 767, 98), (429, 744, 105), (426, 719, 113)],
        [(403, 795, 62), (420, 769, 64), (424, 749, 63), (425, 728, 63)],
    ],
}


def studio(build):
    import bpy
    label = "GEO-body_" + ("female" if build == "small" else "male") + "_realistic"
    with bpy.data.libraries.load(str(CACHE / "human-base.blend"), link=False) as (_, dst):
        dst.objects = [label]
    obj = dst.objects[0]
    mesh = obj.data
    v = np.array([p.co[:] for p in mesh.vertices]) @ Y_TO_Z
    v[:, 1] -= v[:, 1].min()
    polygons = []
    uv = np.array([p.uv[:] for p in mesh.uv_layers.active.data])
    # Canonical cyclic start, applied to each polygon and its face-varying UVs.
    for p in mesh.polygons:
        face = np.asarray(p.vertices[:])
        shift = -np.argmin(face)
        polygons.append(np.roll(face, shift).tolist())
        sl = slice(p.loop_start, p.loop_start + p.loop_total)
        uv[sl] = np.roll(uv[sl], shift, axis=0)
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    points = STUDIO[build]
    j = dict(zip(("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"), np.array(points[:6]) * 0.001))
    for side, sign in SIDES.items():
        for key, center in zip(("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase"), points[6:14]):
            j[side + key] = np.array(center) * [sign, 1, 1] * 0.001
        for digit, bones in zip(FINGERS, points[14:]):
            for k, center in enumerate(bones, 1):
                j[side + "Hand" + digit + str(k)] = np.array(center) * [sign, 1, 1] * 0.001
    v, j = unit_height(v, j, HEIGHT[build])
    return Source("studio", build, v, polygons, uv, j, {"source": label, "level": 0})


def hm08(build):
    small = build == "small"
    description = dict(frame="female" if small else "male", years=35, height=HEIGHT[build])
    space = mpfb_space.BodySpace(description)
    changes = {"Muscle": 0.1, "Mass": 0.1} if small else {
        "Muscle": 0.48, "Mass": 0.25, "Shoulder span": 0.12
    }
    v = space.geometry([changes.get(name, 0) for name in space.names])
    reg = (mpfb_space.rig_data()[2] @ v).reshape(2, -1, 3)
    j = {key: reg[0, i] for i, key in enumerate(space.bones) if key not in mpfb_space.EYES}
    for side in SIDES:
        for digit in FINGERS:
            key = side + "Hand" + digit
            j[key + "4"] = reg[1, space.bones.index(key + "3")]
    _, uv, faces, ft, groups = mpfb_space._load_obj(mpfb_space.TEMPLATES / "base.obj")
    skin = groups["body"]
    return Source("hm08", build, v[:mpfb_space.BODY_VERTEX_COUNT], faces[skin].tolist(),
                  uv[ft[skin]].reshape(-1, 2), j, {**description, **changes})


def load(candidate, build):
    result = {"mhr": mhr, "soma": soma, "studio": studio, "hm08": hm08}[candidate](build)
    if not np.isfinite(result.v).all() or not np.isfinite(result.uv).all():
        raise ValueError("Nonfinite source")
    return result


if __name__ == "__main__":
    verify("--fetch" in sys.argv)
