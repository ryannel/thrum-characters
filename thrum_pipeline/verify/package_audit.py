"""Runtime package & solver-agnostic physics companion auditor (M0-D → M3).

Validates a complete exported character runtime package against our locked contracts:
- GLB structure, Khronos glTF-Validator, and Blender↔Three.js dense reload (`audit_glb`)
- Power-of-two texture dimensions (`<= max_texture_size`) and `Body` morph budget (`<= max_body_morphs`)
- Headless Godot 4.8 import & `custom_aabb` (`audit_godot_glb`, when installed)
- Solver-agnostic `garment_physics.json` (`layer_index`, `coupling_mode`, physical energy params)
- Volumetric flesh readiness `soft_tissue.json` (`thickness`, `stiffness`, `damping`, `sliding`)
- 32-bit canonical-scalp `hair_roots.npz` (valid indices & barycentric coordinates)
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .glb_audit import audit_glb, parse_glb_chunks
from .godot_audit import audit_godot_glb
from .glb_audit import find_godot_binary, find_thrum_cook_binary

VALID_COUPLING_MODES = frozenset({"tight_coupled_compression", "loose_draped"})


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def audit_glb_textures_and_morph_budget(
    glb_path: Path,
    *,
    max_texture_size: int = 2048,
    max_body_morphs: int = 96,
) -> dict[str, Any]:
    """Check embedded GLB image dimensions (power-of-two <= max) and Body morph count."""
    gltf, bin_chunk = parse_glb_chunks(glb_path)
    images = gltf.get("images", [])
    bvs = gltf.get("bufferViews", [])

    tex_details: list[dict[str, Any]] = []
    tex_violations: list[str] = []
    for idx, img_meta in enumerate(images):
        bv_idx = img_meta.get("bufferView")
        if bv_idx is None:
            continue
        bv = bvs[bv_idx]
        offset = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        raw = bin_chunk[offset : offset + length]
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
        pot = _is_power_of_two(w) and _is_power_of_two(h)
        within_max = (w <= max_texture_size) and (h <= max_texture_size)
        name = img_meta.get("name", f"image_{idx}")
        tex_details.append({"name": name, "width": w, "height": h, "power_of_two": pot})
        if not pot:
            tex_violations.append(f"Image '{name}' is non-power-of-two ({w}x{h})")
        if not within_max:
            tex_violations.append(f"Image '{name}' exceeds max texture size {max_texture_size} ({w}x{h})")

    body_morphs = 0
    for mesh in gltf.get("meshes", []):
        mname = str(mesh.get("name", ""))
        if mname.lower() == "body" or mname.lower().startswith("body"):
            for prim in mesh.get("primitives", []):
                body_morphs = max(body_morphs, len(prim.get("targets", [])))

    morph_violations: list[str] = []
    if body_morphs > max_body_morphs:
        morph_violations.append(
            f"Body primitive has {body_morphs} morph targets (budget <= {max_body_morphs})"
        )

    reasons = tex_violations + morph_violations
    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "body_morph_targets": body_morphs,
        "max_body_morphs": max_body_morphs,
        "textures": tex_details,
    }


def validate_garment_physics_companion(data: dict[str, Any]) -> dict[str, Any]:
    """Validate solver-agnostic garment physics companion JSON (`NeDO`/`Newton`/`Genesis`/`Thrum`)."""
    reasons: list[str] = []
    garments = data.get("garments") if isinstance(data.get("garments"), list) else [data]
    if not garments:
        reasons.append("garment_physics.json contains 0 garment entries")
    for idx, g in enumerate(garments):
        if not isinstance(g, dict):
            reasons.append(f"garments[{idx}] is not a dict")
            continue
        label = str(g.get("name", f"garments[{idx}]"))
        layer = g.get("layer_index")
        if not isinstance(layer, int) or layer < 1 or layer > 5:
            reasons.append(f"{label}: layer_index must be int in [1, 5], got {layer!r}")
        mode = g.get("coupling_mode")
        if mode not in VALID_COUPLING_MODES:
            reasons.append(f"{label}: coupling_mode must be in {sorted(VALID_COUPLING_MODES)}, got {mode!r}")
        for key in ("density_kg_m2", "stretch_stiffness", "bend_stiffness", "thickness_mm", "friction"):
            val = g.get(key)
            if not isinstance(val, (int, float)) or not np.isfinite(val) or val < 0.0:
                reasons.append(f"{label}: '{key}' must be finite >= 0, got {val!r}")
        pr = g.get("poisson_ratio")
        if not isinstance(pr, (int, float)) or not np.isfinite(pr) or not (0.0 <= pr < 0.5):
            reasons.append(f"{label}: poisson_ratio must be in [0, 0.5), got {pr!r}")
    return {"passed": len(reasons) == 0, "reasons": reasons, "garment_count": len(garments)}


def validate_soft_tissue_companion(data: dict[str, Any]) -> dict[str, Any]:
    """Validate volumetric soft-tissue companion metadata (`thickness`, `stiffness`, `damping`, `sliding`)."""
    reasons: list[str] = []
    required = ("thickness", "stiffness", "damping", "sliding")
    regions = data.get("regions") if isinstance(data.get("regions"), dict) else data
    has_fields = all(k in data for k in required)
    has_regions = isinstance(regions, dict) and len(regions) > 0 and all(
        isinstance(v, dict) and all(k in v for k in required)
        for v in regions.values()
        if isinstance(v, dict)
    )
    if not (has_fields or has_regions):
        reasons.append(
            f"soft_tissue.json must provide top-level or per-region {required}"
        )
    if "watertight_body" in data and data["watertight_body"] is not True:
        reasons.append("soft_tissue.json reports watertight_body != True")
    return {"passed": len(reasons) == 0, "reasons": reasons}


def validate_hair_roots_npz(npz_path: Path) -> dict[str, Any]:
    """Validate canonical-scalp 32-bit hair attachment table (`hair_roots.npz`)."""
    reasons: list[str] = []
    raw = np.load(Path(npz_path), allow_pickle=False)
    keys = set(raw.files)

    tri_key = next((k for k in ("tri_indices", "triangle_indices", "triangles", "triangle", "tri_idx", "face_indices") if k in keys), None)
    bary_key = next((k for k in ("barycentric", "bary", "bary_coords", "weights") if k in keys), None)
    if tri_key is None:
        reasons.append(f"hair_roots.npz missing triangle index array (found keys: {sorted(keys)})")
    else:
        tris = raw[tri_key]
        if tris.dtype not in (np.uint32, np.int32, np.int64, np.uint64):
            reasons.append(f"hair_roots triangle indices must be >=32-bit int, got {tris.dtype}")
        if tris.size == 0:
            reasons.append("hair_roots triangle indices array is empty")
        elif int(np.min(tris)) < 0:
            reasons.append("hair_roots contains negative triangle index")

    if bary_key is not None:
        bary = np.asarray(raw[bary_key], dtype=np.float64)
        if not np.all(np.isfinite(bary)):
            reasons.append("hair_roots barycentric coordinates contain NaN/Inf")
        elif bary.ndim == 2 and bary.shape[1] == 3:
            sums = bary.sum(axis=1)
            if not np.allclose(sums, 1.0, atol=1e-3):
                reasons.append(f"hair_roots barycentric sums deviate from 1.0 (min={sums.min():.4f}, max={sums.max():.4f})")
            if float(bary.min()) < -1e-3:
                reasons.append(f"hair_roots has negative barycentric weight ({bary.min():.4f})")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "keys": sorted(keys),
        "root_count": int(raw[tri_key].shape[0]) if tri_key is not None else 0,
    }


def audit_runtime_package(
    package_dir: Path,
    glb_name: str,
    *,
    max_texture_size: int = 2048,
    max_body_morphs: int = 96,
    run_reload: bool = True,
) -> dict[str, Any]:
    """Run complete M0-D/M3 verification on a runtime package directory."""
    pkg = Path(package_dir)
    glb_path = pkg / glb_name
    reasons: list[str] = []

    glb_rep = audit_glb(glb_path, check_blender_three_reload=run_reload)
    if not glb_rep["passed"]:
        reasons.extend([f"audit_glb: {r}" for r in glb_rep["reasons"]])

    budget_rep = audit_glb_textures_and_morph_budget(
        glb_path, max_texture_size=max_texture_size, max_body_morphs=max_body_morphs
    )
    if not budget_rep["passed"]:
        reasons.extend([f"budget: {r}" for r in budget_rep["reasons"]])

    godot_rep: dict[str, Any] | None = None
    if find_godot_binary() is not None:
        aabb_path = pkg / "custom_aabb.json"
        use_bounds: Path | None = None
        if aabb_path.is_file():
            try:
                aabb_meta = json.loads(aabb_path.read_text(encoding="utf-8"))
                if aabb_meta.get("assetSHA256") == glb_rep["structure"]["sha256"]:
                    use_bounds = aabb_path
            except Exception:
                use_bounds = None
        godot_rep = audit_godot_glb(glb_path, bounds_path=use_bounds)
        if not godot_rep["passed"]:
            reasons.extend([f"godot: {r}" for r in godot_rep.get("reasons", [])])

    garment_rep: dict[str, Any] | None = None
    gp_path = pkg / "garment_physics.json"
    if gp_path.is_file():
        garment_rep = validate_garment_physics_companion(json.loads(gp_path.read_text(encoding="utf-8")))
        if not garment_rep["passed"]:
            reasons.extend([f"garment_physics: {r}" for r in garment_rep["reasons"]])

    tissue_rep: dict[str, Any] | None = None
    st_path = pkg / "soft_tissue.json"
    if st_path.is_file():
        tissue_rep = validate_soft_tissue_companion(json.loads(st_path.read_text(encoding="utf-8")))
        if not tissue_rep["passed"]:
            reasons.extend([f"soft_tissue: {r}" for r in tissue_rep["reasons"]])

    hair_rep: dict[str, Any] | None = None
    hr_path = pkg / "hair_roots.npz"
    if hr_path.is_file():
        hair_rep = validate_hair_roots_npz(hr_path)
        if not hair_rep["passed"]:
            reasons.extend([f"hair_roots: {r}" for r in hair_rep["reasons"]])

    return {
        "package_dir": str(pkg),
        "glb": str(glb_path),
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "thrum_cook_available": find_thrum_cook_binary() is not None,
        "glb_audit": glb_rep,
        "budget_audit": budget_rep,
        "godot_audit": godot_rep,
        "garment_physics": garment_rep,
        "soft_tissue": tissue_rep,
        "hair_roots": hair_rep,
    }
