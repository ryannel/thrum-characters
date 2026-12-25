"""Independent geometric, GLB/reload, and regression verification modules."""

from .geometry import (
    DeformationGateReport,
    build_proof116_regression_fixture,
    dense_reload_error_mm,
    evaluate_deformation_gate,
    evaluate_reload_gate,
    normal_orientation_dots,
    principal_stretch,
    resolve_region_class,
    rigid_joint_error_mm,
)
from .glb_audit import (
    audit_blend_file,
    audit_glb,
    audit_glb_structure,
    find_godot_binary,
    find_thrum_cook_binary,
    parse_glb_chunks,
    run_gltf_validator_and_three_inspect,
)
from .godot_audit import audit_godot_glb
from .proof116_replay import is_proof116_cache_available, replay_proof116_candidate

__all__ = [
    "DeformationGateReport",
    "audit_blend_file",
    "audit_glb",
    "audit_glb_structure",
    "audit_godot_glb",
    "build_proof116_regression_fixture",
    "dense_reload_error_mm",
    "evaluate_deformation_gate",
    "evaluate_reload_gate",
    "find_godot_binary",
    "find_thrum_cook_binary",
    "is_proof116_cache_available",
    "normal_orientation_dots",
    "parse_glb_chunks",
    "principal_stretch",
    "replay_proof116_candidate",
    "resolve_region_class",
    "rigid_joint_error_mm",
    "run_gltf_validator_and_three_inspect",
]
