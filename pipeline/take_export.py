"""Non-destructive publication from a saved 84 master. Work only in memory."""

import sys
from pathlib import Path
import bpy
import bmesh


def surface(body):
    """Evaluate the same mask and subdivision stencils for every authored key.

    Blender's apply-modifiers option otherwise discards the morphs. Evaluate a
    disposable, unposed duplicate to include artist edits and keep the original
    keyframe slots. Only linear, fixed-topology modifiers are supported here.
    """
    import numpy as np

    copy = body.copy()
    copy.data = body.data.copy()
    bpy.context.collection.objects.link(copy)
    if any(m.type not in ("ARMATURE", "SUBSURF", "MASK") for m in copy.modifiers):
        raise ValueError("Unsupported body modifier")
    for modifier in copy.modifiers:
        if modifier.type == "ARMATURE":
            modifier.show_viewport = False
    morphs = copy.data.shape_keys
    morphs.animation_data_clear()
    for key in morphs.key_blocks:
        key.value = 0.0
    graph = bpy.context.evaluated_depsgraph_get()
    original = body.data.shape_keys
    settings = [(key.name, key.value) for key in original.key_blocks]
    original.name = "Cage control channels"
    for index, (name, value) in enumerate(settings):
        key = morphs.key_blocks[name]
        if index:
            key.value = 1.0
        graph.update()
        evaluated = copy.evaluated_get(graph)
        if not index:
            body.data = bpy.data.meshes.new_from_object(
                evaluated, preserve_all_data_layers=True, depsgraph=graph
            )
            points = np.empty(3 * len(body.data.vertices), dtype="f")
            body.shape_key_add(name=name)
        else:
            if len(evaluated.data.vertices) * 3 != len(points):
                raise ValueError("Varying topology in " + name)
            evaluated.data.vertices.foreach_get("co", points)
            target = body.shape_key_add(name=name, from_mix=False)
            target.data.foreach_set("co", points)
            target.value = value
            key.value = 0.0
    keys = body.data.shape_keys
    if original.animation_data:
        before = original.animation_data
        after = keys.animation_data_create()
        after.action = before.action
        if after.action:
            after.action_slot = before.action_slot
        for track in before.nla_tracks:
            new = after.nla_tracks.new()
            new.name = track.name
            new.mute = track.mute
            for strip in track.strips:
                dest = new.strips.new(strip.name, int(strip.frame_start), strip.action)
                dest.action_slot = strip.action_slot
    bpy.data.objects.remove(copy, do_unlink=True)


def publish(folder, *, subdivide=False):
    bpy.ops.wm.open_mainfile(filepath=str(folder / "take.blend"))
    body = bpy.data.objects["Body"]
    assert all(im.packed_file for im in bpy.data.images if im.source == "FILE")
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = body
    body.select_set(True)
    if subdivide:
        surface(body)
    for m in list(body.modifiers):
        if m.type in ("MASK", "SUBSURF"):
            body.modifiers.remove(m)
    if not subdivide:
        mask = body.vertex_groups["Under outfit"].index
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(body.data)
        layer = bm.verts.layers.deform.active
        hidden = [v for v in bm.verts if v[layer].get(mask, 0) > 0.5]
        bmesh.ops.delete(bm, geom=hidden, context="VERTS")
        bmesh.update_edit_mesh(body.data)
        bpy.ops.object.mode_set(mode="OBJECT")
    # Blender clears unkeyed morphs when switching actions. Preserve
    # artist-authored rest layers in every clip, only on the export copy.
    keys = body.data.shape_keys
    for channel in ("Profile", "Sculpt"):
        if channel not in keys.key_blocks:
            continue
        profile = keys.key_blocks[channel]
        slot_id = keys.animation_data.action_slot.identifier
        for action in bpy.data.actions:
            slot = action.slots.get(slot_id)
            if slot is None:
                continue
            bag = action.layers[0].strips[0].channelbag(slot)
            path = profile.path_from_id("value")
            if not any(curve.data_path == path for curve in bag.fcurves):
                curve = bag.fcurves.new(data_path=path, index=0)
                curve.keyframe_points.insert(0, profile.value)
    bpy.ops.export_scene.gltf(
        filepath=str(folder / "roundtrip.glb"),
        export_format="GLB",
        export_frame_range=True,
        export_tangents=True,
        export_armature_object_remove=True,
        export_animation_mode="ACTIONS",
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        publish(Path(".cache/take84").resolve() / name)
