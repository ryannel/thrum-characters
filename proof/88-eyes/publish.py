"""Blender rebuild and independent reopen for the material and optics variants."""

import sys, time, json
from pathlib import Path
import numpy as np
import bpy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from base import human, config, ramp
from take_master import master, blender
from take_export import publish


def protect(ref, delta, scale):
    # A shift that clears the eyelid margin can move the lower socket
    # through the globe. Feather outside the entire swept binocular region.
    x, y, z = ((ref - np.r_[0.0, ref[[6785, 6828], 1:].mean(0)]) / scale).T
    radius = np.hypot((abs(x) - 31.25) / 21.0, y / 17.0)
    return delta * ramp(1.05, 1.58, radius)[:, None]


def run(folder):
    start = time.monotonic()
    name = folder.name
    master(folder)
    body = bpy.data.objects["Body"]
    ref = np.load(folder / "body.npz")["v"]
    delta = np.load(ROOT / ".cache/shape85" / name / "left.npy")
    if not np.all(np.isfinite(delta)) or delta.shape != ref.shape:
        raise ValueError(name)
    scale = np.ptp(ref[:, 1]) / np.ptp(human(config(name))[:13380, 1] * 100)
    delta = protect(ref, delta, scale)
    key = body.shape_key_add(name="Profile", from_mix=False)
    key.data.foreach_set("co", blender(ref + delta * scale).astype("f").ravel())
    key.value = 1.0
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "take.blend"))
    publish(folder, subdivide=True)
    stats = dict(
        seconds=round(time.monotonic() - start, 2),
        size=(folder / "roundtrip.glb").stat().st_size,
    )
    (folder / "publish.json").write_text(json.dumps(stats))
    print(folder.name, stats, flush=True)


if __name__ == "__main__":
    cache = ROOT / ".cache" / sys.argv[1]
    if cache.name not in ("eyes88", "light87"):
        raise ValueError(cache)
    for n in sys.argv[2:]:
        run(cache / n)
