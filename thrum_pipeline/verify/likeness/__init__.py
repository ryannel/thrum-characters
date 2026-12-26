"""Whole-body, head, and ear likeness & visual realism verification suite.

Evaluates any 3D character GLB (head-only POC, full-body GNM, or CC0 control)
against multi-view reference images with calibrated wiggle room:
- Supports both exact known cameras and automatic pluggable camera pose solving
- Measures whole-body & head silhouette contours, dedicated ear placement/shape,
  dense 729-landmark (GLR vit_large) regional anatomy, multi-scale skin sharpness
  & UV texel density, perceptual identity similarity, and progressive ray-lock drift
- Anchors promotion gates against our earlier POC heads so visual regressions fail
  automatically even when rigging and export checks pass.
"""

from .camera_solve import CameraEstimate, extract_foreground_mask, solve_orbit_camera_from_silhouette
from .metrics import (
    DEFAULT_LIKENESS_THRESHOLDS,
    evaluate_ray_lock_step,
    measure_ear_likeness,
    measure_facial_landmarks_glr,
    measure_glb_texel_density,
    measure_perceptual_identity,
    measure_silhouette_contour,
    measure_surface_fidelity,
)
from .runner import evaluate_glb_likeness, compare_against_floor

__all__ = [
    "CameraEstimate",
    "DEFAULT_LIKENESS_THRESHOLDS",
    "compare_against_floor",
    "evaluate_glb_likeness",
    "evaluate_ray_lock_step",
    "extract_foreground_mask",
    "measure_ear_likeness",
    "measure_facial_landmarks_glr",
    "measure_glb_texel_density",
    "measure_perceptual_identity",
    "measure_silhouette_contour",
    "measure_surface_fidelity",
    "solve_orbit_camera_from_silhouette",
]
