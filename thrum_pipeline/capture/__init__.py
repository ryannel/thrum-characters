"""Modular capture providers for Stage 1 design and reference acquisition."""

from .providers import (
    CaptureProviderSpec,
    CaptureRequest,
    CaptureResult,
    PolicyRejectionError,
    build_default_registry,
    execute_with_fallback,
    plan_capture,
)

__all__ = [
    "CaptureProviderSpec",
    "CaptureRequest",
    "CaptureResult",
    "PolicyRejectionError",
    "build_default_registry",
    "execute_with_fallback",
    "plan_capture",
]
