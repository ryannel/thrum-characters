"""Reusable layer operations shared by the body, radiance and anatomy passes."""

import numpy as np
from PIL import Image
import shutil
from target import RAW
from multires import limit
from harness.patch import subset
from base import ramp, catmull


def protect(layers, space, rig):
    block = space.skin[
        :,
        [
            "Hand" in k or "Head" in k or "Foot" in k or "ToeBase" in k
            for k in space.bones[:-2]
        ],
    ].sum(1)
    free = 1.0 - ramp(0.035, 0.57, block)
    for d in layers[:-1]:
        op, _ = catmull(len(free), d["q"])
        free = op @ free
    y = layers[-1]["v"][:, 1]
    free *= ramp(rig["Head"][0, 1] - 0.015, rig["Neck"][0, 1] - 0.025, y)
    free *= ramp(rig["LeftFoot"][0, 1] - 0.012, rig["LeftFoot"][0, 1] + 0.044, y)
    return free


def slice_data(source, level, space):
    layers = [dict(np.load(source / f"level{i}.npz")) for i in range(level + 1)]
    free = protect(layers, space, np.load(source / "joints.npz"))
    idx, q = subset(layers[-1]["q"], free > 0.0001, 4)
    v = limit(layers[-1]["v"], layers[-1]["q"])[idx]
    return v, idx, q, free[idx], layers


def source_size(bank, view):
    with Image.open(RAW / bank["frames"][view]["job"] / "image.png") as original:
        return original.size


def stats(x):
    return np.percentile(x, [10, 50, 90, 99, 100]).round(5).tolist() if len(x) else []


def inherit(source, dest, level, layer, delta):
    if source == dest:
        raise ValueError("Keep the control")
    for p in ["face.npz", "oral.npz", "joints.npz", "blink.npz"] + [
        f"level{i}.npz" for i in range(level)
    ]:
        shutil.copyfile(source / p, dest / p)
    updated = dict(layer, v=layer["v"] + delta, delta=layer["delta"] + delta)
    np.savez(dest / f"level{level}.npz", **updated)
    old = layer["v"]
    v = updated["v"]
    q = layer["q"]
    count = level
    for i in range(level + 1, 5):
        path = source / f"level{i}.npz"
        if not path.exists():
            break
        op, q = catmull(len(v), q)
        with np.load(path) as child:
            if not np.array_equal(q, child["q"]) or not np.allclose(
                (op @ old) + child["delta"], child["v"], atol=1.0e-8, rtol=0.0
            ):
                raise ValueError(f"Stale source at {i}")
            old = child["v"]
            v = (op @ v) + child["delta"]
            np.savez(dest / path.name, v=v, q=q, delta=child["delta"])
        del op
        count = i
    return count
