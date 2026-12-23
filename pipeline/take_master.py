"""Reopen the runtime rig, restore the continuous quad body and reversible wardrobe mask."""

import sys
from pathlib import Path
import bpy
import numpy as np


def blender(a):
    return a[:, [0, 2, 1]] * [1, -1, 1]


def master(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = 60
    bpy.ops.import_scene.gltf(
        filepath=str(folder / "take.glb"), bone_heuristic="TEMPERANCE"
    )
    scene = bpy.context.scene
    scene.render.fps = 60
    scene.frame_start = 0
    scene.frame_end = 420
    body = bpy.data.objects["Body"]
    rig = body.find_armature()
    assert rig
    with np.load(folder / "body.npz") as data:
        mesh = bpy.data.meshes.new("Continuous HM08")
        mesh.from_pydata(blender(data["v"]).tolist(), [], data["f"].tolist())
        mesh.materials.append(body.data.materials[0])
        layer = mesh.uv_layers.new(name="Surface")
        layer.data.foreach_set("uv", data["uv"].astype("f").ravel())
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
        old = body.data.shape_keys
        names = [b.name for b in old.key_blocks][1:]
        body.data = mesh
        body.vertex_groups.clear()
        for name, weights in zip(data["bones"], data["w"].T):
            assert name in rig.data.bones, name
            group = body.vertex_groups.new(name=str(name))
            for i in np.flatnonzero(weights > 0):
                group.add([int(i)], float(weights[i]), "REPLACE")
        body.shape_key_add(name="Basis")
        for name in names:
            key = body.shape_key_add(name=name, from_mix=False)
            key.data.foreach_set(
                "co", blender(data["v"] + data[name]).astype("f").ravel()
            )
        if old.animation_data:
            anim = mesh.shape_keys.animation_data_create()
            anim.action = old.animation_data.action
            if anim.action:
                anim.action_slot = old.animation_data.action_slot
            for track in old.animation_data.nla_tracks:
                dest = anim.nla_tracks.new()
                dest.name = track.name
                dest.mute = track.mute
                for s in track.strips:
                    strip = dest.strips.new(s.name, int(s.frame_start), s.action)
                    strip.action_slot = s.action_slot
        group = body.vertex_groups.new(name="Under outfit")
        # Preserve border quads just as the runtime crop does.
        covered = data["mask"].copy()
        f = data["f"]
        covered[f[~covered[f].all(1)].ravel()] = False
        group.add(np.flatnonzero(covered).tolist(), 1.0, "REPLACE")
        mask = body.modifiers.new("Hide under outfit", "MASK")
        mask.vertex_group = group.name
        mask.invert_vertex_group = True
        sub = body.modifiers.new("Surface", "SUBSURF")
        sub.levels = sub.render_levels = 1
    for ob in scene.objects:
        ob.select_set(False)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    scene.frame_set(200)
    bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version = 0
    path = str(folder / "take.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    body = bpy.data.objects["Body"]
    assert len(body.data.vertices) == 13380 and all(
        len(f.vertices) == 4 for f in body.data.polygons
    )
    print(
        folder.name, len(body.data.polygons), list(bpy.data.actions.keys()), flush=True
    )
    for t in (0, 200, 316, 416):
        bpy.context.scene.frame_set(t)
        print(
            t,
            body.find_armature().pose.bones["Hips"].head[:],
            body.data.shape_keys.key_blocks["jawOpen"].value,
            flush=True,
        )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        master(Path(".cache/take84").resolve() / name)
