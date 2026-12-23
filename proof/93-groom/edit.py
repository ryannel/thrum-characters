"""Comb a saved Blender guide layer and regenerate cards without rebuilding the person."""

import argparse, json, time, struct
from pathlib import Path
import numpy as np
from rig import CACHE, DEV, digest
from base import unit, ramp
from hair_blender import bpy, blender_xyz
from cards import build
from publish import assemble


def read(path, g):
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    o = bpy.data.objects["Groom Guides"]
    o.hide_set(False)
    rig = o.parent
    if rig != bpy.data.objects["Body"].find_armature() or o.parent_bone != "Head":
        raise ValueError("Guide transform")
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    if not np.allclose(o.matrix_world, np.eye(4), atol=1e-5):
        raise ValueError("Expected bind coordinates")
    if o["guideDonor"] != str(g["style"]):
        raise ValueError("Incorrect donor")
    dat = o.data
    original = g["points"]
    if len(dat.curves) != len(original) or any(
        len(c.points) != original.shape[1] for c in dat.curves
    ):
        raise ValueError("Only fixed-topology edits supported")
    uid = np.empty(len(original), "i")
    dat.attributes["guide_id"].data.foreach_get("value", uid)
    if not np.array_equal(uid, g["uid"]):
        raise ValueError("Reordered guides")
    v = np.empty(original.shape, "f")
    dat.position_data.foreach_get("vector", v.ravel())
    points = v[..., [0, 2, 1]] * [1000, 1000, -1000]
    if (
        not np.isfinite(points).all()
        or abs(points[:, 0] - original[:, 0]).max() > 0.001
    ):
        raise ValueError("Rebinding required after a root edit")
    for label, key in [("mobility", "soft"), ("release_fraction", "release")]:
        values = np.empty(len(original), "f")
        dat.attributes[label].data.foreach_get("value", values)
        # Mobility is a multiplier. Flyaway guides can exceed unity.
        upper = 1 if key == "release" else 1.3
        if not np.isfinite(values).all() or np.any((values < 0) | (values > upper)):
            raise ValueError("Out of range " + label)
        g[key] = values
    return o, points


def example(path, g, dest):
    """Fixed outward comb and a second independent edit to the jacket."""
    o, v = read(path, g)
    q = v - g["center"]
    # Raise and fan the upper left-hand locks. Leave root anchors fixed.
    d = unit(q + [0, 52, -12])
    amount = ramp(12, -42, q[..., 0]) * ramp(-15, 70, q[..., 1])
    v += 27 * d * (amount * np.linspace(0, 1, v.shape[1]) ** 1.25)[..., None]
    o.data.position_data.foreach_set(
        "vector", np.ascontiguousarray(blender_xyz(v * 0.001), "f").ravel()
    )
    o.data.update_tag()
    suit = bpy.data.objects["Suit"]
    material = suit.data.materials[0]
    shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    # Change a separate channel the exporter serializes.
    port = shader.inputs["Metallic"]
    if port.is_linked:
        raise ValueError("Unexpected suit shader")
    port.default_value = 0.035
    suit["tailorNote"] = "Separate wardrobe edit"
    o.parent.data.pose_position = "POSE"
    o.hide_set(True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(dest))


def republish(n, master=None):
    start = time.monotonic()
    folder = CACHE / n
    dest = folder / "edited"
    dest.mkdir(exist_ok=True)
    fit = json.loads((folder / "fit.json").read_text())
    g = dict(np.load(folder / "guides.npz"))
    demo = master is None
    if demo:
        master = dest / "artist.blend"
        example(folder / "take.blend", g, master)
    if master.resolve() == (dest / "take.blend").resolve():
        raise ValueError("Save the edited file outside the publication target")
    _, points = read(master, g)
    change = np.linalg.norm(g["points"] - points, axis=2)
    if demo and change.max() < 3:
        raise ValueError("No edit")
    g["points"] = points
    fit.update(edited=digest(master))
    (dest / "fit.json").write_text(json.dumps(fit, indent=2))
    np.savez(dest / "guides.npz", **g)
    style = str(g["style"])
    build(n, style, dest)
    assemble(n, style, dest, edited=master)
    _, after = read(dest / "take.blend", g)
    assert np.max(np.abs(points - after)) < 0.001
    before = np.load(folder / "cards.npz")["pos"]
    final = np.load(dest / "cards.npz")["pos"]
    moved = np.linalg.norm(final - before, axis=-1).max(axis=(1, 2))
    if demo:
        assert bpy.data.objects["Suit"]["tailorNote"] == "Separate wardrobe edit"
        with (dest / "roundtrip.glb").open("rb") as f:
            doc = json.loads(f.read(struct.unpack_from("<I", f.read(20), 12)[0]))
        idx = next(o["mesh"] for o in doc["nodes"] if o["name"] == "Suit")
        k = doc["meshes"][idx]["primitives"][0]["material"]
        metallic = doc["materials"][k]["pbrMetallicRoughness"]["metallicFactor"]
        assert abs(metallic - 0.035) < 1e-5
        assert moved.max() > 2
    report = dict(
        method="demo" if demo else "file",
        seconds=round(time.monotonic() - start, 2),
        maxGuideMm=float(change.max()),
        maxPinMm=float(change[:, 0].max()),
        maxCardMm=float(moved.max()),
        movedCards=int((moved > 1).sum()),
        cards=len(moved),
    )
    (dest / "edit.json").write_text(json.dumps(report, indent=2))
    print(n, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", choices=DEV + ["sanaa", "lev"])
    p.add_argument("--master", type=Path)
    a = p.parse_args()
    if a.master and len(a.names) != 1:
        p.error("Specify one recipient per edited file")
    for name in a.names:
        republish(name, a.master)
