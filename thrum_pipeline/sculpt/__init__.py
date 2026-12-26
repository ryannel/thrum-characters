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
from .eye_locks import (
    EyeGlobeFit,
    build_lacrimal_wet_edge_strip,
    extract_ordered_eyelid_rim,
    fit_eye_globe_sphere,
    measure_iris_and_pupil_radius_mm,
)
from .inspector_export import export_sculpt_inspector_bundle
from .multires_transfer import (
    attach_multires_layers_blender,
    compute_limit_chain,
    match_multires_vertex_order,
    quad_corner_uv_grid,
)
from .normal_depth import (
    calibrate_depth_irls,
    compute_skin_vertex_normals_torch,
    compute_visible_skin_vertices,
    decode_depth_map,
    decode_normal_map,
    verify_normal_map_sign,
)
from .people_locks import (
    MultiresSculptResult,
    align_profile_ears,
    compute_people_freedom_mask,
    enforce_eyeball_clearance,
    export_multires_clay_glb,
    extract_gnm_skin_submesh,
    solve_gnm_multires_sculpt,
)
from .ray_lock_solver import (
    SculptConfig,
    SculptResult,
    evaluate_sculpt_3d_against_ground_truth,
    fit_whole_body_and_head_sculpt,
)
from .sparse_multires import (
    CameraModel,
    LevelOptions,
    MultiresLevelResult,
    SparseSurfaceIntegrator,
    ViewSensor,
    catmull_clark_limit,
    catmull_clark_operator,
    run_progressive_multires_sculpt,
)

__all__ = [
    "CameraModel",
    "EyeGlobeFit",
    "LevelOptions",
    "MultiresLevelResult",
    "MultiresSculptResult",
    "SculptConfig",
    "SculptResult",
    "SparseSurfaceIntegrator",
    "ViewSensor",
    "align_profile_ears",
    "attach_multires_layers_blender",
    "build_lacrimal_wet_edge_strip",
    "calibrate_depth_irls",
    "catmull_clark_limit",
    "catmull_clark_operator",
    "compute_limit_chain",
    "compute_people_freedom_mask",
    "compute_skin_vertex_normals_torch",
    "compute_visible_skin_vertices",
    "decode_depth_map",
    "decode_normal_map",
    "enforce_eyeball_clearance",
    "evaluate_sculpt_3d_against_ground_truth",
    "export_multires_clay_glb",
    "export_sculpt_clay_glb",
    "export_sculpt_inspector_bundle",
    "extract_gnm_skin_submesh",
    "extract_ordered_eyelid_rim",
    "fit_eye_globe_sphere",
    "fit_whole_body_and_head_sculpt",
    "match_multires_vertex_order",
    "measure_iris_and_pupil_radius_mm",
    "quad_corner_uv_grid",
    "render_clay_inspection_sheet",
    "run_progressive_multires_sculpt",
    "solve_gnm_multires_sculpt",
    "verify_normal_map_sign",
]
