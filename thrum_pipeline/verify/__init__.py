"""Verification gates and regression fixtures for Thrum Characters."""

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

__all__ = [
    "DeformationGateReport",
    "build_proof116_regression_fixture",
    "dense_reload_error_mm",
    "evaluate_deformation_gate",
    "evaluate_reload_gate",
    "normal_orientation_dots",
    "principal_stretch",
    "resolve_region_class",
    "rigid_joint_error_mm",
]
