"""Cross-check compiler GLBs against Khronos, Three.js and the local headless Godot."""

import argparse
import json
from pathlib import Path
import subprocess
from ...receipts import atomic_write_json, sha256_file
from ...verify.godot_audit import audit_godot_glb
from ...verify.glb_audit import GLTF_INSPECT_SCRIPT


def inspect(path, godot=True):
    summary = json.loads(path.with_suffix(".json").read_text())
    digest = sha256_file(path)
    if summary["glb_sha256"] != digest:
        raise ValueError(f"{path} and manifest disagree")
    proc = subprocess.run(
        ["node", str(GLTF_INSPECT_SCRIPT), str(path)], capture_output=True, check=True
    )
    parsed = json.loads(proc.stdout)
    engine = audit_godot_glb(path) if godot else None
    validator = parsed["validator"]
    counts = {k: v for k, v in parsed["threejs"].items() if k != "meshes"}
    ok = (
        validator["passed"]
        and counts["totalTriangles"] == summary["triangles"]
        and parsed["assetSHA256"] == digest
    )
    if godot:
        ok = ok and engine["passed"]
    return dict(
        passed=ok, sha256=digest, validator=validator, three=counts, godot=engine
    )


def run(paths, out, godot=True):
    reports = {}
    for path in paths:
        result = inspect(path, godot)
        reports[str(path)] = result
        print(
            path,
            result["passed"],
            result["three"]["totalTriangles"],
            result["validator"]["numErrors"],
            result["validator"]["numWarnings"],
            result["godot"]["reasons"] if godot else [],
            flush=True,
        )
        atomic_write_json(out, reports)
    return all(r["passed"] for r in reports.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--no-godot", dest="godot", action="store_false")
    raise SystemExit(0 if run(**vars(p.parse_args())) else 1)
