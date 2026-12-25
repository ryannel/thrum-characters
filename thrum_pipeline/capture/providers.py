"""Modular Stage 1 design/reference capture providers with holdout, licence, and offline guards."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..contract import assert_not_holdout, load_contract
from ..receipts import atomic_write_bytes, atomic_write_json, require_online, sha256_bytes, sha256_file


class PolicyRejectionError(RuntimeError):
    """Raised when an image provider refuses a prompt on safety/policy grounds.

    Policy refusals halt the request for a compliant prompt/design revision
    rather than silently falling back to a territorially restricted model.
    """


class TransientProviderError(RuntimeError):
    """Raised on transient network/5xx errors eligible for bounded retry."""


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
    digest: str
    replayed_from_cache: bool
    metadata: dict[str, Any]


@dataclass(frozen=True)
class CaptureProviderSpec:
    name: str
    vendor: str
    eligible_for_production: bool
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
            eligible_for_production=bool(info.get("eligible_for_production", False)),
            coverage_mode=info["coverage_mode"],
            release_tier=info["release_tier"],
            runner=runners.get(name),
        )
    return registry


def _check_provider_eligibility(
    spec: CaptureProviderSpec,
    *,
    allow_restricted_provider: bool,
    written_grant_ref: str | None,
) -> None:
    if not spec.eligible_for_production:
        if not (allow_restricted_provider and written_grant_ref and written_grant_ref.strip()):
            raise PermissionError(
                f"Provider '{spec.name}' is not eligible for production routing "
                f"(tier: {spec.release_tier}). Pass allow_restricted_provider=True with a "
                "verified written_grant_ref only for approved private R&D or cleared releases."
            )


def plan_capture(
    requests: list[CaptureRequest],
    *,
    provider: str | None = None,
    allow_frozen_holdout: bool = False,
    allow_restricted_provider: bool = False,
    written_grant_ref: str | None = None,
) -> dict[str, Any]:
    """Dry-run inventory without network calls or disk writes."""
    contract = load_contract()
    for req in requests:
        assert_not_holdout(
            req.character_id,
            allow_frozen_holdout=allow_frozen_holdout,
            contract=contract,
        )
    cfg = contract["capture_providers"]
    chosen = provider or cfg["primary"]
    if chosen not in cfg["providers"]:
        raise ValueError(f"Unknown capture provider '{chosen}'")
    registry = build_default_registry()
    spec = registry[chosen]
    _check_provider_eligibility(
        spec,
        allow_restricted_provider=allow_restricted_provider,
        written_grant_ref=written_grant_ref,
    )
    return {
        "provider": spec.name,
        "vendor": spec.vendor,
        "eligible_for_production": spec.eligible_for_production,
        "release_tier": spec.release_tier,
        "coverage_mode": spec.coverage_mode,
        "written_grant_ref": written_grant_ref,
        "request_count": len(requests),
        "views": [r.view_name for r in requests],
    }


def _cache_paths(cache_dir: Path, request: CaptureRequest, provider: str) -> tuple[Path, Path]:
    stem = f"{request.view_name}__{provider}"
    return cache_dir / f"{stem}.png", cache_dir / f"{stem}.receipt.json"


def execute_capture(
    request: CaptureRequest,
    registry: dict[str, CaptureProviderSpec],
    *,
    provider: str | None = None,
    cache_dir: Path | None = None,
    max_transient_retries: int = 2,
    allow_frozen_holdout: bool = False,
    allow_restricted_provider: bool = False,
    written_grant_ref: str | None = None,
) -> CaptureResult:
    """Execute or replay a single-provider capture with holdout, licence, and receipt checks.

    - Replays verified cached outputs cleanly when present (even with THRUM_OFFLINE=1).
    - Halts immediately on PolicyRejectionError (never auto-routes to restricted models).
    - Retries only TransientProviderError up to max_transient_retries.
    - Persists image bytes and receipt atomically when cache_dir is supplied.
    """
    contract = load_contract()
    assert_not_holdout(
        request.character_id,
        allow_frozen_holdout=allow_frozen_holdout,
        contract=contract,
    )
    chosen = provider or contract["capture_providers"]["primary"]
    if chosen not in registry:
        raise ValueError(f"Unknown capture provider '{chosen}'")
    spec = registry[chosen]
    _check_provider_eligibility(
        spec,
        allow_restricted_provider=allow_restricted_provider,
        written_grant_ref=written_grant_ref,
    )

    if cache_dir is not None:
        img_path, rec_path = _cache_paths(Path(cache_dir), request, spec.name)
        if img_path.exists() and rec_path.exists():
            receipt = json.loads(rec_path.read_text(encoding="utf-8"))
            actual = sha256_file(img_path)
            if receipt.get("image_sha256") != actual:
                raise ValueError(f"Cached capture digest mismatch for {img_path}")
            return CaptureResult(
                provider=spec.name,
                release_tier=spec.release_tier,
                image_bytes=img_path.read_bytes(),
                digest=actual,
                replayed_from_cache=True,
                metadata=receipt,
            )

    require_online(f"capture:{request.character_id}:{request.view_name}:{spec.name}")
    if spec.runner is None:
        raise RuntimeError(f"Capture provider '{spec.name}' has no configured runner")

    last_err: Exception | None = None
    for attempt in range(1, max_transient_retries + 1):
        try:
            payload = spec.runner(request)
            digest = sha256_bytes(payload)
            metadata = {
                "character_id": request.character_id,
                "view_name": request.view_name,
                "provider": spec.name,
                "vendor": spec.vendor,
                "release_tier": spec.release_tier,
                "coverage_mode": spec.coverage_mode,
                "width": request.width,
                "height": request.height,
                "seed": request.seed,
                "reference_digests": list(request.reference_digests),
                "written_grant_ref": written_grant_ref,
                "attempt": attempt,
                "image_sha256": digest,
            }
            if cache_dir is not None:
                img_path, rec_path = _cache_paths(Path(cache_dir), request, spec.name)
                atomic_write_bytes(img_path, payload)
                atomic_write_json(rec_path, metadata)
            return CaptureResult(
                provider=spec.name,
                release_tier=spec.release_tier,
                image_bytes=payload,
                digest=digest,
                replayed_from_cache=False,
                metadata=metadata,
            )
        except TransientProviderError as exc:
            last_err = exc

    raise TransientProviderError(
        f"Provider '{spec.name}' failed after {max_transient_retries} transient attempts: {last_err}"
    )
