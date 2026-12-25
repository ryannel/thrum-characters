"""Day-0 interchange contract loader, schema validation, and holdout guardrails."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "assets" / "contract" / "interchange.json"

REQUIRED_CONTRACT_KEYS = (
    "contract_version",
    "units",
    "coordinates",
    "parts",
    "runtime_uv_rules",
    "anatomy_layers",
    "semantic_landmarks",
    "portability_tiers",
    "capture_providers",
    "verification_thresholds",
    "holdouts",
    "quarantined_legacy_prefixes",
)

REQUIRED_STAGE_KEYS = (
    "character_id",
    "stage",
    "topology_version",
    "inputs",
    "outputs",
)

REQUIRED_PROVENANCE_KEYS = (
    "character_id",
    "release_tier",
    "base_licenses",
    "assets",
)


def load_contract(path: Path = CONTRACT_PATH) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_CONTRACT_KEYS if k not in data]
    if missing:
        raise ValueError(f"Interchange contract missing keys: {missing}")
    if data["units"].get("length") != "metre":
        raise ValueError("Interchange contract must use metres")
    if data["runtime_uv_rules"].get("udims_allowed_in_gltf") is not False:
        raise ValueError("UDIMs must be disabled in runtime glTF exports")
    return data


def assert_not_holdout(
    character_id: str,
    *,
    allow_frozen_holdout: bool = False,
    contract: dict[str, Any] | None = None,
) -> None:
    """Prevent accidental development tuning on reserved holdout subjects."""
    cfg = contract if contract is not None else load_contract()
    reserved = {s.lower() for s in cfg["holdouts"]["reserved_ids"]}
    if character_id.strip().lower() in reserved and not allow_frozen_holdout:
        raise PermissionError(
            f"Subject '{character_id}' is a reserved holdout. "
            "Do not use during development; pass allow_frozen_holdout=True only for frozen M4 evaluation."
        )


def validate_stage_manifest(manifest: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_STAGE_KEYS if k not in manifest]
    if missing:
        raise ValueError(f"Stage manifest missing required keys: {missing}")
    for section in ("inputs", "outputs"):
        entries = manifest[section]
        if not isinstance(entries, dict):
            raise ValueError(f"Stage manifest '{section}' must map path -> sha256 digest")
        for rel_path, digest in entries.items():
            if not isinstance(rel_path, str) or not rel_path:
                raise ValueError(f"Invalid path key in {section}")
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"Expected 64-char SHA-256 hex digest for {rel_path}")


def validate_provenance_manifest(manifest: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_PROVENANCE_KEYS if k not in manifest]
    if missing:
        raise ValueError(f"Provenance manifest missing required keys: {missing}")
    assets = manifest["assets"]
    if not isinstance(assets, list) or not assets:
        raise ValueError("Provenance manifest must list at least one asset entry")
    for item in assets:
        for field in ("path", "source", "license", "sha256"):
            if field not in item or not item[field]:
                raise ValueError(f"Provenance asset entry missing '{field}'")
