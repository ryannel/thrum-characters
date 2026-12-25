"""Modular Stage 1 design/reference capture providers with offline safety and fallback routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ..contract import load_contract
from ..receipts import require_online


class PolicyRejectionError(RuntimeError):
    """Raised when an image provider refuses a prompt on safety/policy grounds."""


@dataclass(frozen=True)
class CaptureRequest:
    character_id: str
    view_name: str
    prompt: str
    width: int
    height: int
    seed: int | None = None
    reference_digests: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaptureResult:
    provider: str
    release_tier: str
    image_bytes: bytes
    metadata: dict[str, Any]


@dataclass(frozen=True)
class CaptureProviderSpec:
    name: str
    vendor: str
    coverage_mode: str
    release_tier: str
    runner: Callable[[CaptureRequest], bytes] | None = None


def build_default_registry(
    runners: dict[str, Callable[[CaptureRequest], bytes]] | None = None,
) -> dict[str, CaptureProviderSpec]:
    cfg = load_contract()["capture_providers"]["providers"]
    runners = runners or {}
    registry: dict[str, CaptureProviderSpec] = {}
    for name, info in cfg.items():
        registry[name] = CaptureProviderSpec(
            name=name,
            vendor=info["vendor"],
            coverage_mode=info["coverage_mode"],
            release_tier=info["release_tier"],
            runner=runners.get(name),
        )
    return registry


def plan_capture(
    requests: list[CaptureRequest],
    *,
    preferred_provider: str | None = None,
) -> dict[str, Any]:
    """Dry-run inventory without network calls or disk writes."""
    cfg = load_contract()["capture_providers"]
    primary = preferred_provider or cfg["primary"]
    if primary not in cfg["providers"]:
        raise ValueError(f"Unknown capture provider '{primary}'")
    return {
        "primary_provider": primary,
        "fallback_order": [primary]
        + [p for p in cfg["fallback_order"] if p != primary],
        "release_tier": cfg["providers"][primary]["release_tier"],
        "coverage_mode": cfg["providers"][primary]["coverage_mode"],
        "request_count": len(requests),
        "views": [r.view_name for r in requests],
    }


def execute_with_fallback(
    request: CaptureRequest,
    registry: dict[str, CaptureProviderSpec],
    *,
    provider_order: list[str] | None = None,
    max_rejections_per_provider: int = 2,
) -> CaptureResult:
    """Execute a capture request, falling back cleanly on policy rejections.

    Respects THRUM_OFFLINE=1 before invoking any provider runner.
    """
    require_online(f"capture:{request.character_id}:{request.view_name}")
    cfg = load_contract()["capture_providers"]
    order = provider_order or list(cfg["fallback_order"])
    rejections: list[dict[str, str]] = []

    for name in order:
        if name not in registry:
            raise ValueError(f"Unknown capture provider '{name}'")
        spec = registry[name]
        if spec.runner is None:
            continue
        for attempt in range(1, max_rejections_per_provider + 1):
            try:
                image_bytes = spec.runner(request)
                return CaptureResult(
                    provider=spec.name,
                    release_tier=spec.release_tier,
                    image_bytes=image_bytes,
                    metadata={
                        "vendor": spec.vendor,
                        "coverage_mode": spec.coverage_mode,
                        "attempt": attempt,
                        "prior_rejections": rejections,
                    },
                )
            except PolicyRejectionError as exc:
                rejections.append(
                    {"provider": spec.name, "attempt": str(attempt), "reason": str(exc)}
                )

    raise PolicyRejectionError(
        f"All configured capture providers rejected or lacked runners for "
        f"{request.character_id}/{request.view_name}: {rejections}"
    )
