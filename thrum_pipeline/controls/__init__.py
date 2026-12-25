"""Deterministic known-geometry 3D control set generation and camera verification."""

from .known_geometry import (
    FITTING_CAMERAS,
    LIGHTING_PRESETS,
    UNFAMILIAR_CAMERAS,
    build_control_subject,
    build_default_control_set,
)

__all__ = [
    "FITTING_CAMERAS",
    "LIGHTING_PRESETS",
    "UNFAMILIAR_CAMERAS",
    "build_control_subject",
    "build_default_control_set",
]
