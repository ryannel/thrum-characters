"""Headless Godot 4.8 Tier 1a (stock) and Tier 1b (custom_aabb) portability audit."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ..receipts import sha256_file
from .glb_audit import find_godot_binary

GODOT_INSPECT_SCRIPT = Path(__file__).resolve().with_name("godot_inspect.gd")


def audit_godot_glb(
    glb_path: Path,
    *,
    bounds_path: Path | None = None,
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Run headless Godot 4.8 GLTFDocument import + clip stepping + optional custom_aabb audit."""
    godot = find_godot_binary()
    if godot is None:
        raise FileNotFoundError(
            "Godot 4.8 binary not found (expected .cache/engine95/Godot.app/Contents/MacOS/Godot or GODOT_BIN)"
        )
    glb = Path(glb_path).resolve()
    if not glb.is_file():
        raise FileNotFoundError(f"GLB not found: {glb}")

    glb_sha = sha256_file(glb)
    reasons: list[str] = []
    if bounds_path is not None:
        bpath = Path(bounds_path).resolve()
        bdata = json.loads(bpath.read_text(encoding="utf-8"))
        if bdata.get("assetSHA256") != glb_sha:
            raise ValueError(
                f"custom_aabb assetSHA256 mismatch: expected {glb_sha}, got {bdata.get('assetSHA256')!r}"
            )
    else:
        bpath = None

    with tempfile.TemporaryDirectory(prefix="thrum_godot_audit_") as tmp:
        out_json = Path(tmp) / "godot_report.json"
        cmd = [
            str(godot),
            "--headless",
            "--script",
            str(GODOT_INSPECT_SCRIPT),
            "--",
            str(glb),
            str(out_json),
        ]
        if bpath is not None:
            cmd.append(str(bpath))
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        if not out_json.is_file():
            raise RuntimeError(
                f"Godot headless audit did not emit report (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()[-800:]}"
            )
        report = json.loads(out_json.read_text(encoding="utf-8"))
        reasons.extend(report.get("reasons", []))
        report["asset_sha256"] = glb_sha
        report["passed"] = len(reasons) == 0 and bool(report.get("passed"))
        report["reasons"] = reasons
        return report
