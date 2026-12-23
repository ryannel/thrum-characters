"""Preserve an independent sculpt layer, clip slots and both versions of the normal map."""

import sys, time, json, shutil, argparse
from pathlib import Path
import numpy as np
import bpy

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "proof/93-groom")]
from take_export import publish
from publish import repair_tangents
from rig import digest


def add_layer(body, field):
    keys = body.data.shape_keys.key_blocks
    if "Sculpt" in keys or "Profile" not in keys:
        raise ValueError("Expected the study 93 cage")
    dz = field["front"] * float(field["scale"])
    basis = np.empty((len(dz), 3), "f")
    if len(body.data.vertices) != len(basis) or abs(dz).max() > 0.005:
        raise ValueError("Wrong topology or units")
    keys[0].data.foreach_get("co", basis.ravel())
    layer = body.shape_key_add(name="Sculpt", from_mix=False)
    basis[:, 1] -= dz
    layer.data.foreach_set("co", basis.ravel())
    layer.value = 1.0


def rebake(body, out):
    skin = body.data.materials[0]
    nodes = skin.node_tree.nodes
    slope = next(
        n
        for n in nodes
        if n.type == "TEX_IMAGE" and n.label == "Study 90 · direction correction"
    )
    old = nodes.new("ShaderNodeTexImage")
    old.image = slope.image
    old.location = slope.location[0] + 380, slope.location[1] - 420
    old.label = slope.label
    slope.image = bpy.data.images.load(str(out / "residual.png"))
    slope.image.colorspace_settings.name = "Non-Color"
    slope.label = "Study 94 · residual on Sculpt"
    slope.image.pack()


def build(n, final):
    start = time.monotonic()
    work = ROOT / ".cache/diff94" / n
    out = work if final else work / "combined"
    out.mkdir(exist_ok=True)
    src = ROOT / ".cache/groom93" / n
    if (
        digest(src / "roundtrip.glb")
        != json.loads((src / "verified.json").read_text())["glb"]
    ):
        raise ValueError("Stale groom")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.open_mainfile(filepath=str(src / "take.blend"), use_scripts=False)
    body = bpy.data.objects["Body"]
    field = np.load(work / "front-only.npz")
    add_layer(body, field)
    if final:
        rebake(body, work)
        for f in ("guides.npz", "cards.npz"):
            shutil.copyfile(src / f, work / f)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "take.blend"))
    publish(out, subdivide=True)
    file = out / "roundtrip.glb"
    fixed = repair_tangents(file)
    bpy.ops.wm.open_mainfile(filepath=str(out / "take.blend"), use_scripts=False)
    body = bpy.data.objects["Body"]
    keys = body.data.shape_keys.key_blocks

    def coords(key):
        a = np.empty(3 * len(body.data.vertices), "f")
        key.data.foreach_get("co", a)
        return a.reshape(-1, 3)

    diff = coords(keys["Sculpt"]) - coords(keys[0])
    np.testing.assert_array_equal(diff[:, [0, 2]], 0)
    np.testing.assert_allclose(
        -diff[:, 1], field["front"] * float(field["scale"]), atol=2e-8, rtol=0
    )
    assert keys["Sculpt"].value == keys["Profile"].value == 1
    assert "Groom Guides" in bpy.data.objects and "Suit" in bpy.data.objects
    report = dict(
        seconds=round(time.monotonic() - start, 2),
        size=file.stat().st_size,
        sha256=digest(file),
        master=digest(out / "take.blend"),
        input=digest(src / "take.blend"),
        field=digest(work / "front-only.npz"),
        rebuiltTangents=fixed,
    )
    (out / "publish.json").write_text(json.dumps(report, indent=2))
    print(n, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    for n in args.names:
        build(n, args.final)
