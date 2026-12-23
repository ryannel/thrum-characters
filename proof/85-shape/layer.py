"""Publish just the left profile layer. No learned field enters this Blender file."""

import sys
from pathlib import Path
import numpy as np
import bpy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from base import human, config
from take_master import blender
from take_export import publish


def layer(name):
    old = ROOT / ".cache/take84" / name
    folder = ROOT / ".cache/shape85" / name
    bpy.ops.wm.open_mainfile(filepath=str(old / "take.blend"))
    ob = bpy.data.objects["Body"]
    ref = np.load(old / "body.npz")["v"]
    delta = np.load(folder / "left.npy")
    if not np.all(np.isfinite(delta)) or delta.shape != ref.shape:
        raise ValueError(name)
    scale = np.ptp(ref[:, 1]) / np.ptp(human(config(name))[:13380, 1] * 100)
    key = ob.shape_key_add(name="Profile", from_mix=False)
    key.data.foreach_set("co", blender(ref + delta * scale).astype("f").ravel())
    key.value = 1.0
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "take.blend"))
    publish(folder)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        layer(name)
