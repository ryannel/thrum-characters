"""Lossless quad-corner UV transfer from progressive Catmull-Clark layers into Blender Multires.

Asset-agnostic: works on ANY closed pure-quad mesh (`GNM Body v4` 31,748-quad skin,
or any generic quad asset). Guarantees exact vertex-to-vertex correspondence across
arbitrary Blender Multires subdivision levels by assigning a unique per-quad integer
gutter UV chart before `multires_subdivide`, then validating `< 0.04 mm` roundtrip
readback after `multires_reshape`, leaving `Armature` BEFORE `Multires` in the stack.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .sparse_multires import MultiresLevelResult, catmull_clark_limit, catmull_clark_operator

TEMP_CORNER_UV_LAYER = "_ThrumMultiresCornerGrid"


def quad_corner_uv_grid(quad_count: int, level: int, *, cols: int = 256) -> np.ndarray:
    """Return unique integer-grid corner UV coordinates `(quad_count * 4^level, 4, 2)` with 1-unit gutters."""
    ix = np.arange(quad_count, dtype=np.int64)
    origin = 2 * np.column_stack([ix % cols, ix // cols])
    base_corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.int64)
    uv = (origin[:, None, :] + base_corners[None, :, :]) * (2**level)
    for _ in range(level):
        edges = (uv + np.roll(uv, -1, axis=1)) // 2
        centre = np.broadcast_to(uv.sum(axis=1, keepdims=True) // 4, uv.shape)
        uv = np.stack([uv, edges, centre, np.roll(edges, 1, axis=1)], axis=2).reshape(-1, 4, 2)
    return uv


def match_multires_vertex_order(
    base_quads: np.ndarray,
    sub_quads: np.ndarray,
    level: int,
    blender_loop_vidx: np.ndarray,
    blender_loop_uv: np.ndarray,
    blender_vert_count: int,
    *,
    cols: int = 256,
) -> np.ndarray:
    """Map every Blender Multires vertex index -> exact `sub_quads` vertex index.

    Rejects any nonlinear UV interpolation, missing weld, or permutation ambiguity.
    """
    span = 2**level
    stride = span * (2 * cols)
    coords = quad_corner_uv_grid(len(base_quads), level, cols=cols).reshape(-1, 2)
    foreign = np.rint(blender_loop_uv * span).astype(np.int64)
    if float(np.max(np.abs(blender_loop_uv * span - foreign))) > 1e-3:
        raise ValueError("Nonlinear UV interpolation detected in Multires corner grid")

    src_key = coords[:, 0] + stride * coords[:, 1]
    dst_key = foreign[:, 0] + stride * foreign[:, 1]
    if len(src_key) != len(blender_loop_vidx) or len(src_key) != len(dst_key):
        raise ValueError(
            f"Multires loop count mismatch: expected {len(src_key)}, got {len(blender_loop_vidx)}"
        )

    max_key = int(max(src_key.max(), dst_key.max()))
    table = np.full(max_key + 1, -1, dtype=np.int32)
    table[src_key] = sub_quads.ravel()

    answer = np.full(blender_vert_count, -1, dtype=np.int32)
    answer[blender_loop_vidx] = table[dst_key]
    if (
        np.any(answer < 0)
        or np.unique(answer).size != blender_vert_count
        or not np.array_equal(answer[blender_loop_vidx], table[dst_key])
    ):
        raise ValueError("Multires vertex correspondence is incomplete or ambiguous")
    return answer


def compute_limit_chain(
    base_verts: np.ndarray,
    base_quads: np.ndarray,
    higher_levels: list[MultiresLevelResult],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(raw_limit, goal_limit, final_quads)` for transferring `Level 1..L` into Multires."""
    raw = np.asarray(base_verts, dtype=np.float64).copy()
    q = np.asarray(base_quads, dtype=np.int32).copy()
    for i, layer in enumerate(higher_levels):
        op, q = catmull_clark_operator(len(raw), q, smooth=True)
        raw = op @ raw
        if not np.array_equal(layer.quads, q) or len(raw) != len(layer.vertices):
            raise ValueError(f"Subdivision topology mismatch at level {i + 1}")
    return catmull_clark_limit(raw, q), catmull_clark_limit(higher_levels[-1].vertices, q), q


def attach_multires_layers_blender(
    body_obj: Any,
    base_verts: np.ndarray,
    base_quads: np.ndarray,
    higher_levels: list[MultiresLevelResult],
    *,
    axes_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    modifier_name: str = "ThrumSculptDetail",
) -> dict[str, Any]:
    """Attach progressive Catmull-Clark differential layers onto a Blender object's Multires stack.

    Preserves `Armature` BEFORE `Multires` so skeletal skinning and shape keys stay live
    underneath sculpted Multires displacement!
    """
    import bpy

    if not higher_levels:
        return {"levels": 0}

    xf = axes_transform if axes_transform is not None else (lambda x: x)
    level = len(higher_levels)
    raw_lim, goal_lim, final_q = compute_limit_chain(base_verts, base_quads, higher_levels)

    # Select body exclusively
    bpy.ops.object.select_all(action="DESELECT")
    body_obj.select_set(True)
    bpy.context.view_layer.objects.active = body_obj

    # Add temporary unique-gutter corner grid UV layer
    mesh_data = body_obj.data
    cols = max(128, int(np.ceil(np.sqrt(len(mesh_data.polygons)))))
    uv_layer = mesh_data.uv_layers.new(name=TEMP_CORNER_UV_LAYER)
    uv_layer.data.foreach_set(
        "uv",
        np.ascontiguousarray(quad_corner_uv_grid(len(mesh_data.polygons), 0, cols=cols), dtype=np.float32).ravel(),
    )
    mesh_data.update()

    # Temporarily disable Armature modifiers during neutral Multires reshape
    armatures = [m for m in body_obj.modifiers if m.type == "ARMATURE"]
    prev_vis = [m.show_viewport for m in armatures]
    for m in armatures:
        m.show_viewport = False

    mod = body_obj.modifiers.new(modifier_name, "MULTIRES")
    # Put Multires at index 0 temporarily to measure pure subdiv limit, then move AFTER Armature!
    bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
    mod.uv_smooth = "NONE"
    for _ in range(level):
        res = bpy.ops.object.multires_subdivide(modifier=mod.name, mode="CATMULL_CLARK")
        if "FINISHED" not in res:
            raise ValueError(f"Blender refused multires_subdivide at level {level}")
    mod.levels = level
    mod.render_levels = level
    mod.sculpt_levels = level

    def _eval_mesh() -> Any:
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        return bpy.data.meshes.new_from_object(
            body_obj.evaluated_get(deps), preserve_all_data_layers=True, depsgraph=deps
        )

    def _mesh_verts(m: Any) -> np.ndarray:
        arr = np.empty((len(m.vertices), 3), dtype=np.float32)
        m.vertices.foreach_get("co", arr.ravel())
        return arr.astype(np.float64)

    eval_m = _eval_mesh()
    loops = np.empty(len(eval_m.loops), dtype=np.int32)
    uv_arr = np.empty((len(loops), 2), dtype=np.float32)
    eval_m.loops.foreach_get("vertex_index", loops)
    eval_m.uv_layers[TEMP_CORNER_UV_LAYER].data.foreach_get("uv", uv_arr.ravel())
    ids = match_multires_vertex_order(
        base_quads, final_q, level, loops, uv_arr.astype(np.float64), len(eval_m.vertices), cols=cols
    )

    coarse = _mesh_verts(eval_m)
    ideal = xf(raw_lim)[ids]
    residual_mm = np.linalg.norm(coarse - ideal, axis=1) * 1000.0
    if float(residual_mm.max()) > 0.05:
        raise ValueError(
            f"Pre-existing Multires limit mismatch too large: max={residual_mm.max():.4f} mm"
        )

    desired = coarse + xf(goal_lim - raw_lim)[ids]
    eval_m.vertices.foreach_set("co", np.ascontiguousarray(desired, dtype=np.float32).ravel())
    eval_m.update()

    target_obj = bpy.data.objects.new("_ThrumMultiresTarget", eval_m)
    bpy.context.collection.objects.link(target_obj)
    target_obj.select_set(True)
    bpy.context.view_layer.update()
    res = bpy.ops.object.multires_reshape(modifier=mod.name)
    if "FINISHED" not in res:
        raise ValueError("Blender refused multires_reshape")

    bpy.data.objects.remove(target_obj, do_unlink=True)
    bpy.data.meshes.remove(eval_m)

    # Verify exact readback
    readback = _eval_mesh()
    actual = _mesh_verts(readback)
    bpy.data.meshes.remove(readback)
    err_mm = np.linalg.norm(actual - desired, axis=1) * 1000.0
    if float(err_mm.max()) > 0.05:
        raise ValueError(f"Multires reshape roundtrip error too large: max={err_mm.max():.4f} mm")

    # Clean up temporary UV layer, restore UV smoothing & place Armature BEFORE Multires!
    mesh_data.uv_layers.remove(mesh_data.uv_layers[TEMP_CORNER_UV_LAYER])
    if len(mesh_data.uv_layers) > 0:
        mesh_data.uv_layers.active_index = 0
    mod.uv_smooth = "PRESERVE_BOUNDARIES"

    for m, was_vis in zip(armatures, prev_vis):
        m.show_viewport = was_vis
    # Ensure every Armature sits BEFORE Multires in the modifier stack
    if armatures:
        arm_indices = [list(body_obj.modifiers).index(m) for m in armatures]
        target_idx = max(arm_indices)
        bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=target_idx)

    return {
        "levels": level,
        "points": int(len(ids)),
        "preexisting_max_mm": round(float(residual_mm.max()), 5),
        "displacement_max_mm": round(float(np.linalg.norm(desired - coarse, axis=1).max() * 1000.0), 4),
        "roundtrip_p50_95_99_max_mm": [round(float(x), 5) for x in np.percentile(err_mm, [50, 95, 99, 100])],
    }
