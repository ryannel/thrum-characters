"""Sculpt Fidelity Test Suite — 6-axis asset-agnostic + people-specialist verification."""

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
    "compare_scorecards",
    "evaluate_sculpt_fidelity",
    "measure_contour_fidelity",
    "measure_depth_fidelity",
    "measure_normal_fidelity",
    "measure_people_features",
    "render_glb_fidelity_passes",
    "render_outline_overlay",
]
