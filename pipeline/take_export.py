"""Non-destructive publication from a saved 84 master. Work only in memory."""

import sys
from pathlib import Path
import bpy
import bmesh


def publish(folder):
    bpy.ops.wm.open_mainfile(filepath=str(folder / "take.blend"))
    body = bpy.data.objects["Body"]
    assert all(im.packed_file for im in bpy.data.images if im.source == "FILE")
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = body
    body.select_set(True)
    for m in list(body.modifiers):
        if m.type in ("MASK", "SUBSURF"):
            body.modifiers.remove(m)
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
    if "Profile" in keys.key_blocks:
        profile = keys.key_blocks["Profile"]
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
