"""Offline-first receipts, SHA-256 hashing, and atomic file persistence."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def is_offline() -> bool:
    return os.environ.get("THRUM_OFFLINE", "").strip().lower() in {"1", "true", "yes"}


def require_online(action: str) -> None:
    if is_offline():
        raise RuntimeError(
            f"Blocked paid/network action '{action}' because THRUM_OFFLINE=1 is set."
        )


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, payload: bytes) -> str:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_bytes(payload)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part") as tmp:
        tmp.write(payload)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, dest)
    return digest


def atomic_write_json(path: Path, data: Any) -> str:
    payload = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return atomic_write_bytes(path, payload)
