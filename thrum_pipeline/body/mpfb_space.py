"""Clean, self-contained extraction of the CC0 MPFB2/HM08 adult parametric body space.

Uses metres, Y-up, +Z-forward internally. Zero imports from legacy `pipeline/`.
Reads only pinned CC0 asset data from `templates/` and `.cache/mpfb2` (verified
by git blob SHA-1 against the pinned MPFB2 revision).
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / "templates"
REV = "0bf1118c5918b60c6f86c7ad7f05fa3cf1012613"
ASSETS = ROOT / ".cache/mpfb2"
TARGETS = "src/mpfb/data/targets/"
BODY_VERTEX_COUNT = 13380
EYES = ("EyeLeft", "EyeRight")

AXES = {
    "Shoulder span": (0.40, "torso/measure-shoulder-dist"),
    "Trunk length": (0.35, "torso/measure-napetowaist-dist"),
    "Pelvis height": (0.28, "torso/measure-waisttohip-dist"),
    "Femur length": (0.24, "legs/measure-upperleg-height"),
    "Shin length": (0.24, "legs/measure-lowerleg-height"),
    "Upper arm length": (0.26, "arms/measure-upperarm-length"),
    "Forearm length": (0.27, "arms/measure-lowerarm-length"),
    "Neck length": (0.32, "neck/measure-neck-height"),
    "Head width": (0.27, "head/head-scale-horiz"),
    "Head length": (0.25, "head/head-scale-vert"),
    "Head depth": (0.19, "head/head-scale-depth"),
    "Neck girth": (0.43, "neck/measure-neck-circ"),
    "Trunk width": (0.39, "torso/torso-scale-horiz"),
    "Trunk depth": (0.39, "torso/torso-scale-depth"),
    "Chest": (0.38, "torso/measure-bust-circ"),
    "Rib cage": (0.36, "torso/measure-underbust-circ"),
    "Waist": (0.47, "torso/measure-waist-circ"),
    "Pelvis width": (0.34, "hip/hip-scale-horiz"),
    "Seat": (0.37, "torso/measure-hips-circ"),
    "Thigh": (0.42, "legs/measure-thigh-circ"),
    "Knee": (0.26, "legs/measure-knee-circ"),
    "Calf": (0.43, "legs/measure-calf-circ"),
    "Upper arm": (0.40, "arms/measure-upperarm-circ"),
    "Forearm": (0.34, "arms/{}-lowerarm-fat"),
    "Wrist": (0.29, "hands/measure-wrist-circ"),
    "Hand": (0.19, "hands/{}-hand-scale"),
    "Foot": (0.18, "feet/{}-foot-scale"),
}


@lru_cache(maxsize=4)
def _load_obj(path: Path):
    v, uv, f, ft = [], [], [], []
    groups: dict[str, list[int]] = {}
    current = "default"
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            parts = line.split()
            if not parts:
                continue
            tag = parts[0]
            if tag == "v":
                v.append(parts[1:4])
            elif tag == "vt":
                uv.append(parts[1:3])
            elif tag == "g":
                current = parts[1]
            elif tag == "f":
                vs = [list(map(int, tok.split("/")[:2])) for tok in parts[1:]]
                groups.setdefault(current, []).append(len(f))
                f.append([k[0] - 1 for k in vs])
                ft.append([k[1] - 1 for k in vs])
    return (
        np.array(v, dtype=float),
        np.array(uv, dtype=float),
        np.array(f, dtype=int),
        np.array(ft, dtype=int),
        groups,
    )


def _quads_to_triangles(q: np.ndarray) -> np.ndarray:
    if q.shape[1] == 3:
        return q
    return np.concatenate([q[:, [0, 1, 2]], q[:, [2, 3, 0]]])


@lru_cache(maxsize=1)
def _pinned_target_hashes() -> dict[str, str]:
    data = subprocess.check_output(
        ["git", "-C", str(ASSETS), "ls-tree", "-r", REV, "--", TARGETS]
    ).decode()
    return {entry.split("\t")[1]: entry.split()[2] for entry in data.splitlines()}


@lru_cache(maxsize=1)
def base_vertices() -> np.ndarray:
    return _load_obj(TEMPLATES / "base.obj")[0] * 0.1


@lru_cache(maxsize=144)
def target_delta(name: str) -> np.ndarray:
    """Read verified CC0 target data from the pinned upstream MPFB2 tree."""
    relative = TARGETS + name + ".target.gz"
    path = ASSETS / relative
    data = path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest()
    if blob != _pinned_target_hashes()[relative]:
        raise ValueError(f"Unexpected target bytes for {relative}")
    v = np.zeros_like(base_vertices())
    rows = np.loadtxt(path)
    v[rows[:, 0].astype(int)] = rows[:, 1:] * 0.1
    return v


def _pair(name: str) -> np.ndarray:
    if "{}" in name:
        return _pair(name.format("l")) + _pair(name.format("r"))
    return (target_delta(name + "-incr") - target_delta(name + "-decr")) * 0.5


@lru_cache(maxsize=1)
def rig_data():
    v, _, f, _, groups = _load_obj(TEMPLATES / "base.obj")
    bones = json.loads((TEMPLATES / "rig.mixamo.json").read_text(encoding="utf-8"))["bones"]
    skin_json = json.loads((TEMPLATES / "weights.mixamo.json").read_text(encoding="utf-8"))["weights"]
    weights = np.zeros((len(v), len(bones)), dtype=float)
    reg = np.zeros((2, len(bones) + 2, len(v)), dtype=float)

    def _indices(slot):
        if slot["strategy"] == "CUBE":
            return np.unique(f[groups[slot["cube_name"]]])
        return slot["vertex_indices"]

    names: list[str] = []
    parent: dict[str, str] = {}
    for i, (name, record) in enumerate(bones.items()):
        key = name.split(":")[-1]
        names.append(key)
        parent[key] = (record["parent"] or "").split(":")[-1]
        arr = np.asarray(skin_json[name], dtype=float)
        weights[arr[:, 0].astype(int), i] = arr[:, 1]
        for j, end_key in enumerate(("head", "tail")):
            ix = _indices(record[end_key])
            reg[j, i, ix] = 1.0 / len(ix)
    for i, side in enumerate("lr"):
        ix = np.unique(f[groups[f"joint-{side}-eye"]])
        reg[:, len(names), ix] = 1.0 / len(ix)
        parent[EYES[i]] = "Head"
        names.append(EYES[i])

    skin = np.maximum(0.0, weights[:BODY_VERTEX_COUNT])
    skin /= skin.sum(axis=1, keepdims=True)
    return (
        tuple(names),
        parent,
        csr_matrix(reg.reshape(-1, len(v))),
        skin,
        _quads_to_triangles(f[groups["body"]]),
    )


def lay_flat(v: np.ndarray, height_m: float) -> np.ndarray:
    ground = v[:BODY_VERTEX_COUNT, 1].min()
    gain = height_m / (v[:BODY_VERTEX_COUNT, 1].max() - ground)
    return (v - np.array([0.0, ground, 0.0])) * gain


def adult_basis(frame: str, years: float | None):
    if frame not in ("male", "female") or (years is not None and not 18 <= years <= 110):
        raise ValueError("This basis is calibrated for adults only")
    old = float(np.clip(((years or 35) - 25) / 65, 0.0, 1.0))

    def _mix(stem: str) -> np.ndarray:
        return sum(
            amount * target_delta(stem.format(frame=frame, age=age))
            for amount, age in ((1.0 - old, "young"), (old, "old"))
        )

    neutral = base_vertices() + np.mean(
        [_mix("macrodetails/" + group + "-{frame}-{age}") for group in ("african", "asian", "caucasian")],
        axis=0,
    )
    controls = {
        "Mass": (0.55, _mix("macrodetails/universal-{frame}-{age}-averagemuscle-maxweight")),
        "Muscle": (0.43, _mix("macrodetails/universal-{frame}-{age}-maxmuscle-averageweight")),
        **{name: (spread, _pair(source)) for name, (spread, source) in AXES.items()},
    }
    if frame == "female":
        controls["Chest projection"] = (
            0.48,
            _mix("breast/{frame}-{age}-averagemuscle-averageweight-maxcup-averagefirmness"),
        )
    return neutral, controls


class BodySpace:
    def __init__(self, description: dict):
        self.height = float(description["height"])
        if not 0.9 <= self.height <= 2.5:
            raise ValueError("Expected adult design height in metres")
        neutral, controls = adult_basis(description["frame"], description.get("years"))
        self.names = list(controls)
        self.sigma = np.array([v[0] for v in controls.values()], dtype=float)
        self.modes = np.stack([base_vertices(), neutral - base_vertices(), *(v[1] for v in controls.values())])
        self.full = self.modes.reshape(len(self.modes), -1)
        self.bones, self.parents, reg, self.skin, self.faces = rig_data()
        self.regressed = np.stack([(reg @ v)[: len(self.bones)] for v in self.modes])
        self.n = len(self.names)

    def geometry(self, x: np.ndarray, frame: bool = True) -> np.ndarray:
        coeffs = np.r_[1.0, float(frame), np.asarray(x, dtype=float)]
        return lay_flat((coeffs @ self.full).reshape(-1, 3), self.height)
