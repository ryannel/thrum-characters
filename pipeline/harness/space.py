"""An adult rest-shape space on the existing Blender master's exact HM08 vertices.

Internally use metres, Y up, Z forward. The same offsets apply to the surface
and the invisible landmark cubes which define all 54 joint centres and tails.
"""

from functools import lru_cache
import hashlib
import json
import subprocess

import numpy as np
from scipy.sparse import csr_matrix
from base import T, ROOT, obj, skeleton, triangles

REV = "0bf1118c5918b60c6f86c7ad7f05fa3cf1012613"
ASSETS = ROOT / ".cache/mpfb2"
TARGETS = "src/mpfb/data/targets/"
BODY = 13380
EYES = ("EyeLeft", "EyeRight")

# One-sigma prior and the positive/negative half axes in CC0 target units.
# A pair moves both sides equally. Left/right posture is solved separately.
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


@lru_cache(maxsize=1)
def assets():
    data = subprocess.check_output(
        ["git", "-C", str(ASSETS), "ls-tree", "-r", REV, "--", TARGETS]
    ).decode()
    return {entry.split("\t")[1]: entry.split()[2] for entry in data.splitlines()}


@lru_cache(maxsize=144)
def delta(name):
    """Read only target data from the pinned upstream tree. No add-on code."""
    relative = TARGETS + name + ".target.gz"
    path = ASSETS / relative
    data = path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest()
    if blob != assets()[relative]:
        raise ValueError(f"Unexpected target bytes for {relative}")
    v = np.zeros_like(base())
    rows = np.loadtxt(path)
    v[rows[:, 0].astype(int)] = rows[:, 1:] * 0.1
    return v


def pair(name):
    if "{}" in name:
        return pair(name.format("l")) + pair(name.format("r"))
    return (delta(name + "-incr") - delta(name + "-decr")) * 0.5


@lru_cache(maxsize=1)
def base():
    return obj(T / "base.obj")[0] * 0.1


@lru_cache(maxsize=1)
def rig_data():
    v, _, f, _, groups = obj(T / "base.obj")
    with (T / "rig.mixamo.json").open() as key:
        bones = json.load(key)["bones"]
    _, weights = skeleton(v)
    reg = np.zeros((2, len(bones) + 2, len(v)))

    def indices(slot):
        if slot["strategy"] == "CUBE":
            return np.unique(f[groups[slot["cube_name"]]])
        return slot["vertex_indices"]

    names = []
    parent = {}
    for i, (name, record) in enumerate(bones.items()):
        key = name.split(":")[-1]
        names.append(key)
        parent[key] = (record["parent"] or "").split(":")[-1]
        for j, k in enumerate(("head", "tail")):
            ix = indices(record[k])
            reg[j, i, ix] = 1 / len(ix)
    for i, side in enumerate("lr"):
        ix = np.unique(f[groups["joint-" + side + "-eye"]])
        reg[:, len(names), ix] = 1 / len(ix)
        parent[EYES[i]] = "Head"
        names.append(EYES[i])
    skin = np.maximum(0, weights[:BODY])
    skin /= skin.sum(1, keepdims=True)
    return (
        tuple(names),
        parent,
        csr_matrix(reg.reshape(-1, len(v))),
        skin,
        triangles(f[groups["body"]]),
    )


def joints(v):
    names, _, reg, _, _ = rig_data()
    a = (reg @ v).reshape(2, len(names), 3)
    a[1, -2:, 2] += 0.0148
    return {k: (p, q) for k, p, q in zip(names, *a)}


def adult(frame, years):
    if frame not in ("male", "female") or (
        years is not None and not 18 <= years <= 110
    ):
        raise ValueError("This basis is calibrated for adults only")
    old = np.clip(((years or 35) - 25) / 65, 0, 1)

    def mix(stem):
        return sum(
            amount * delta(stem.format(frame=frame, age=age))
            for amount, age in ((1 - old, "young"), (old, "old"))
        )

    # Equal contribution from the three template bases. Never infer ancestry.
    neutral = base() + np.mean(
        [
            mix("macrodetails/" + group + "-{frame}-{age}")
            for group in ("african", "asian", "caucasian")
        ],
        0,
    )
    controls = {
        "Mass": (
            0.55,
            mix("macrodetails/universal-{frame}-{age}-averagemuscle-maxweight"),
        ),
        "Muscle": (
            0.43,
            mix("macrodetails/universal-{frame}-{age}-maxmuscle-averageweight"),
        ),
        **{name: (spread, pair(source)) for name, (spread, source) in AXES.items()},
    }
    if frame == "female":
        controls["Chest projection"] = (
            0.48,
            mix(
                "breast/{frame}-{age}-averagemuscle-averageweight-maxcup-averagefirmness"
            ),
        )
    return neutral, controls


def lay_flat(v, h):
    """One unit conversion for *all* attachments, including joint helpers."""
    ground = v[:BODY, 1].min()
    gain = h / (v[:BODY, 1].max() - ground)
    return (v - [0, ground, 0]) * gain


class BodySpace:
    def __init__(self, description):
        self.height = description["height"]
        if not 0.9 <= self.height <= 2.5:
            raise ValueError("Expected adult design height in metres")
        neutral, controls = adult(description["frame"], description["years"])
        self.names = list(controls)
        self.sigma = np.array([v[0] for v in controls.values()])
        self.modes = np.stack(
            [base(), neutral - base(), *(v[1] for v in controls.values())]
        )
        self.full = self.modes.reshape(len(self.modes), -1)
        self.bones, self.parents, reg, self.skin, self.faces = rig_data()
        self.regressed = np.stack([(reg @ v)[: len(self.bones)] for v in self.modes])
        self.n = len(self.names)

    def geometry(self, x, frame=True):
        return lay_flat(
            (np.r_[1.0, float(frame), x] @ self.full).reshape(-1, 3), self.height
        )

    def split(self, x):
        """Absolute rest positions at the end of each reversible edit stage."""
        v = self.geometry(x * 0, False)
        seed = self.geometry(x * 0)
        proportions = np.array(
            [
                k.endswith("length")
                or k
                in (
                    "Pelvis height",
                    "Shoulder span",
                    "Head width",
                    "Head depth",
                    "Hand",
                    "Foot",
                )
                for k in self.names
            ]
        )
        lengths = self.geometry(x * proportions)
        shaped = self.geometry(x)
        return dict(Harness=v, Frame=seed, Proportions=lengths, Volume=shaped)
