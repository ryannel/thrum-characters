"""Clean production pipeline package for Thrum Characters.

Enforces an import boundary against quarantined HM08 portrait patch modules.
"""

from .contract import (
    CONTRACT_PATH,
    assert_not_holdout,
    load_contract,
    validate_provenance_manifest,
    validate_stage_manifest,
)

__all__ = [
    "CONTRACT_PATH",
    "assert_not_holdout",
    "load_contract",
    "validate_provenance_manifest",
    "validate_stage_manifest",
]
