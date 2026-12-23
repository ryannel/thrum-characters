"""Preserve the editable layers, including the previous map, inside a fresh Blender master."""

import sys, json, time
from pathlib import Path
import bpy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from take_export import publish


def pack(n):
    start = time.monotonic()
    out = ROOT / ".cache/relief90" / n
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / ".cache/light87" / n / "take.blend"))
    skin = bpy.data.objects["Body"].data.materials[0]
    nodes = skin.node_tree.nodes
    slope = next(n for n in nodes if n.type == "TEX_IMAGE" and n.image.name == "slope")
    slope.image.use_fake_user = True
    saved = nodes.new("ShaderNodeTexImage")
    saved.image = slope.image
    saved.location = slope.location[0], slope.location[1] - 420
    saved.label = "Study 87 · original fine slope"
    slope.image = bpy.data.images.load(str(out / "relief.png"))
    slope.image.colorspace_settings.name = "Non-Color"
    slope.label = "Study 90 · direction correction"
    slope.image.pack()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "take.blend"))
    publish(out, subdivide=True)
    stats = dict(
        seconds=round(time.monotonic() - start, 2),
        size=(out / "roundtrip.glb").stat().st_size,
    )
    (out / "publish.json").write_text(json.dumps(stats))
    print(n, stats, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        pack(n)
