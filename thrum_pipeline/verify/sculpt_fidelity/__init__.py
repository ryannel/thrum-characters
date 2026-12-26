"""Sculpt Fidelity Test Suite — 6-axis asset-agnostic + people-specialist verification."""

from .body_diagnostics import (
    audit_reference_normals,
    measure_detail_and_artifact_fidelity,
    measure_mesh_nyquist_by_region,
    render_detail_audit_plate,
)
from .metrics import (
    compare_scorecards,
    measure_contour_fidelity,
    measure_depth_fidelity,
    measure_normal_fidelity,
    measure_people_features,
    render_outline_overlay,
)
from .render_passes import render_glb_fidelity_passes
from .suite import DEFAULT_GATES, evaluate_sculpt_fidelity

__all__ = [
    "DEFAULT_GATES",
    "audit_reference_normals",
    "compare_scorecards",
    "evaluate_sculpt_fidelity",
    "measure_contour_fidelity",
    "measure_depth_fidelity",
    "measure_detail_and_artifact_fidelity",
    "measure_mesh_nyquist_by_region",
    "measure_normal_fidelity",
    "measure_people_features",
    "render_detail_audit_plate",
    "render_glb_fidelity_passes",
    "render_outline_overlay",
]
