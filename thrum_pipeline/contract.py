"""Day-0 interchange contract loader, strict manifest validation, and holdout guardrails."""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "assets" / "contract" / "interchange.json"

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_CONTRACT_KEYS = (
    "contract_version",
    "units",
    "coordinates",
    "deformation_spaces",
    "parts",
    "runtime_uv_rules",
    "semantic_landmarks",
    "portability_tiers",
    "capture_providers",
    "region_classes",
    "verification_thresholds",
    "holdouts",
    "quarantined_legacy_prefixes",
)

REQUIRED_STAGE_KEYS = (
    "contract_version",
    "character_id",
    "stage",
    "topology_version",
    "inputs",
    "outputs",
)

REQUIRED_PROVENANCE_KEYS = (
    "contract_version",
    "character_id",
    "release_tier",
    "rights",
    "base_licenses",
    "assets",
)

REQUIRED_RIGHTS_KEYS = (
    "development",
    "editable_delivery",
    "runtime_delivery",
    "replay_distribution",
)


def validate_sha256_hex(digest: Any, label: str = "sha256") -> str:
    if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
        raise ValueError(
            f"Expected 64-char lowercase hex SHA-256 digest for '{label}', got {digest!r}"
        )
    return digest


def validate_relative_path(rel_path: Any, label: str = "path") -> str:
    if not isinstance(rel_path, str) or not rel_path or rel_path.strip() != rel_path:
        raise ValueError(f"Invalid relative path for '{label}': {rel_path!r}")
    if "\\" in rel_path or rel_path.startswith("/") or "\x00" in rel_path:
        raise ValueError(f"Unsafe or non-POSIX relative path for '{label}': {rel_path!r}")
    posix = PurePosixPath(rel_path)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise ValueError(f"Path traversal or empty segment in '{label}': {rel_path!r}")
    return rel_path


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
    if not isinstance(character_id, str) or not character_id.strip():
        raise ValueError("character_id must be a non-empty string")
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
            raise ValueError(f"Stage manifest '{section}' must map relative path -> sha256 digest")
        for rel_path, digest in entries.items():
            validate_relative_path(rel_path, label=f"{section} path")
            validate_sha256_hex(digest, label=f"{section}[{rel_path}]")


def validate_provenance_manifest(manifest: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_PROVENANCE_KEYS if k not in manifest]
    if missing:
        raise ValueError(f"Provenance manifest missing required keys: {missing}")
    rights = manifest["rights"]
    if not isinstance(rights, dict):
        raise ValueError("Provenance 'rights' must be a dict")
    missing_rights = [k for k in REQUIRED_RIGHTS_KEYS if k not in rights or not rights[k]]
    if missing_rights:
        raise ValueError(f"Provenance 'rights' missing required keys: {missing_rights}")
    assets = manifest["assets"]
    if not isinstance(assets, list) or not assets:
        raise ValueError("Provenance manifest must list at least one asset entry")
    for idx, item in enumerate(assets):
        if not isinstance(item, dict):
            raise ValueError(f"Provenance asset entry {idx} must be a dict")
        for field in ("path", "source", "license", "sha256"):
            if field not in item or not item[field]:
                raise ValueError(f"Provenance asset entry {idx} missing '{field}'")
        validate_relative_path(item["path"], label=f"assets[{idx}].path")
        validate_sha256_hex(item["sha256"], label=f"assets[{idx}].sha256")
