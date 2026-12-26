"""Pure-geometry full-body, head, ear, hand, and foot ray-locked clay sculpt solver.

Two-layer architecture on Google GNM Body v4 (Apache 2.0):
1. Layer 1 (Parametric + Neutral Pose Alignment): solves GNM's 352-D identity space
   (`skel_`, `body_`, `hand_`, `face_`, `eyes_`) jointly with A-pose joint angles against
   multi-view full-body + head silhouettes and 638 exact `GLR vit_large` landmarks.
2. Layer 2 (Progressive Multi-View Ray-Locked Surface Sculpt): optimizes a smooth,
   Laplacian-regularized displacement field `dV` across all 37,105 vertices (with optional
   1x Catmull-Clark `hero` subdivision for whole-body high-res detail) using progressive
   front -> profile -> oblique/rear ray locking with calibrated wiggle room.
"""

from .clay_export import export_sculpt_clay_glb, render_clay_inspection_sheet
from .inspector_export import export_sculpt_inspector_bundle
from .normal_depth import (
    calibrate_depth_irls,
    compute_skin_vertex_normals_torch,
    compute_visible_skin_vertices,
    decode_depth_map,
    decode_normal_map,
    verify_normal_map_sign,
)
from .ray_lock_solver import (
    SculptConfig,
    SculptResult,
    evaluate_sculpt_3d_against_ground_truth,
    fit_whole_body_and_head_sculpt,
)

__all__ = [
    "SculptConfig",
    "SculptResult",
    "calibrate_depth_irls",
    "compute_skin_vertex_normals_torch",
    "compute_visible_skin_vertices",
    "decode_depth_map",
    "decode_normal_map",
    "evaluate_sculpt_3d_against_ground_truth",
    "export_sculpt_clay_glb",
    "export_sculpt_inspector_bundle",
    "fit_whole_body_and_head_sculpt",
    "render_clay_inspection_sheet",
    "verify_normal_map_sign",
]
