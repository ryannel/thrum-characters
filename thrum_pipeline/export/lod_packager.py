"""M3 decoupled runtime LOD packager and clean-project portability verifier.

Packages an approved hero GLB + companion files (`custom_aabb.json`, `garment_physics.json`,
`soft_tissue.json`, `hair_roots.npz`, rest cages, `NOTICE.txt`) into a self-contained
multi-LOD runtime package (`lod0.glb`, `lod1.glb`, `lod2.glb`, `asset.json`, `provenance.json`)
and verifies it inside an isolated clean-project temporary directory with zero references
to authoring tools or repository paths.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import load_contract, validate_provenance_manifest
from ..receipts import atomic_write_json, sha256_file
from ..verify.glb_audit import audit_glb, find_godot_binary, find_thrum_cook_binary
from ..verify.godot_audit import audit_godot_glb
from ..verify.package_audit import audit_glb_textures_and_morph_budget


def _thin_disconnected_card_islands(obj, keep_ratio: float) -> None:
    """Thin disconnected hair/brow card meshes by keeping whole card islands (preserving exact [0,1]^2 UVs)."""
    import bmesh

    if keep_ratio >= 0.99:
        return
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()

    visited = set()
    islands: list[list[Any]] = []
    for f in bm.faces:
        if f.index in visited:
            continue
        stack = [f]
        comp = []
        visited.add(f.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.edges:
                for nf in e.link_faces:
                    if nf.index not in visited:
                        visited.add(nf.index)
                        stack.append(nf)
        islands.append(comp)

    if len(islands) <= 1:
        bm.free()
        return

    # Deterministic spatial/index stride thinning so coverage stays even across the entire scalp.
    keep_count = max(1, int(round(len(islands) * keep_ratio)))
    keep_indices = set(np.linspace(0, len(islands) - 1, keep_count, dtype=int).tolist())
    faces_to_delete = [
        face
        for idx, comp in enumerate(islands)
        if idx not in keep_indices
        for face in comp
    ]
    if faces_to_delete:
        bmesh.ops.delete(bm, geom=faces_to_delete, context="FACES")
        bm.to_mesh(mesh)
        mesh.update()
    bm.free()


def _clamp_mesh_uvs(obj) -> None:
    """Clamp all mesh UV loops strictly inside [0.0, 1.0] to prevent decimate seam overshoot."""
    for uv_layer in obj.data.uv_layers:
        for loop in uv_layer.data:
            u, v = loop.uv.x, loop.uv.y
            if u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0:
                loop.uv.x = min(1.0, max(0.0, u))
                loop.uv.y = min(1.0, max(0.0, v))


def _build_decimated_lod_glb(
    src_glb: Path,
    dst_glb: Path,
    *,
    body_ratio: float,
    garment_ratio: float,
    hair_ratio: float,
    drop_cornea: bool = False,
    drop_lashes: bool = False,
    drop_morphs: bool = False,
    export_morph_normals: bool = True,
    max_tex_dim: int = 1024,
) -> dict[str, Any]:
    """Generate a lower-LOD runtime GLB in Blender preserving 4-weight skinning, [0,1]^2 UVs, and clips."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(Path(src_glb).resolve()))

    # Resize packed textures down to power-of-two <= max_tex_dim.
    for img in bpy.data.images:
        w, h = img.size[0], img.size[1]
        if w > max_tex_dim or h > max_tex_dim:
            scale = max_tex_dim / float(max(w, h))
            nw = max(64, 1 << (int(round(w * scale)).bit_length() - 1))
            nh = max(64, 1 << (int(round(h * scale)).bit_length() - 1))
            img.scale(nw, nh)
            img.pack()

    removed: list[str] = []
    for obj in list(bpy.data.objects):
        if obj.type != "MESH":
            continue
        lname = obj.name.lower()
        if (drop_cornea and "cornea" in lname) or (drop_lashes and "lash" in lname):
            removed.append(obj.name)
            bpy.data.objects.remove(obj, do_unlink=True)
            continue

        # Unparent skinned meshes to scene root (keeping Armature modifier intact) so glTF-Validator
        # emits zero NODE_SKINNED_MESH_LOCAL_TRANSFORMS warnings.
        if obj.parent is not None and obj.parent.type == "ARMATURE":
            mw = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = mw

        has_keys = bool(obj.data.shape_keys and len(obj.data.shape_keys.key_blocks) > 1)
        if has_keys and drop_morphs:
            obj.shape_key_clear()
            has_keys = False

        if "hair" in lname or "brow" in lname:
            _thin_disconnected_card_islands(obj, hair_ratio)
        else:
            if "knit" in lname or "trouser" in lname or "garment" in lname:
                ratio = garment_ratio
            elif "body" in lname:
                ratio = body_ratio
            else:
                ratio = min(1.0, body_ratio + 0.15)

            if not has_keys and ratio < 0.99:
                bpy.context.view_layer.objects.active = obj
                mod = obj.modifiers.new(name="LODDecimate", type="DECIMATE")
                mod.decimate_type = "COLLAPSE"
                mod.ratio = float(ratio)
                mod.use_collapse_triangulate = True
                bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
                bpy.ops.object.modifier_apply(modifier=mod.name)

        if obj.vertex_groups:
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
            bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)

        _clamp_mesh_uvs(obj)

    bpy.context.scene.render.fps = 60
    dst = Path(dst_glb)
    dst.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(dst.resolve()),
        export_format="GLB",
        export_yup=True,
        export_tangents=True,
        export_skins=True,
        export_morph=not drop_morphs,
        export_morph_normal=(not drop_morphs) and export_morph_normals,
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_nla_strips=False,
        export_frame_step=1,
        export_all_influences=False,
        export_image_format="AUTO",
    )
    return {"path": str(dst), "removed_objects": removed}


def build_m3_runtime_package(
    character_id: str,
    *,
    src_dir: Path,
    src_glb_name: str,
    out_dir: Path,
    release_tier: str = "dev_m3_candidate",
    base_licenses: list[str] | None = None,
) -> dict[str, Any]:
    """Build a self-contained M3 multi-LOD runtime package (`lod0`–`lod2`, `asset.json`, `provenance.json`)."""
    src = Path(src_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src_glb = src / src_glb_name
    if not src_glb.is_file():
        raise FileNotFoundError(f"Source hero GLB not found: {src_glb}")

    # LOD0: exact lossless copy of the verified hero GLB.
    lod0 = out / "lod0.glb"
    shutil.copy2(src_glb, lod0)

    # LOD1: medium distance — preserves Body/garment position morphs & clips while thinning hair cards & 1024px textures.
    lod1 = out / "lod1.glb"
    _build_decimated_lod_glb(
        lod0,
        lod1,
        body_ratio=1.0,
        garment_ratio=1.0,
        hair_ratio=0.55,
        drop_cornea=False,
        drop_lashes=False,
        drop_morphs=False,
        export_morph_normals=False,
        max_tex_dim=1024,
    )

    # LOD2: far/crowd tier — drops morphs & cornea/lashes, decimates body/garments, thins hair cards, 512px textures.
    lod2 = out / "lod2.glb"
    _build_decimated_lod_glb(
        lod0,
        lod2,
        body_ratio=0.45,
        garment_ratio=0.50,
        hair_ratio=0.30,
        drop_cornea=True,
        drop_lashes=True,
        drop_morphs=True,
        export_morph_normals=False,
        max_tex_dim=512,
    )

    companion_names = (
        "custom_aabb.json",
        "garment_physics.json",
        "soft_tissue.json",
        "hair_roots.npz",
        "Knit_rest.obj",
        "Trousers_rest.obj",
        "NOTICE.txt",
    )
    copied_companions: list[str] = []
    for cname in companion_names:
        cpath = src / cname
        if cpath.is_file():
            shutil.copy2(cpath, out / cname)
            copied_companions.append(cname)

    contract = load_contract()
    lods_meta = {}
    provenance_assets = []
    for lname, lpath, desc in (
        ("lod0", lod0, "Hero close-up runtime GLB (full morphs, 2048px POT textures, dual-shell eyes)"),
        ("lod1", lod1, "Medium-distance runtime GLB (position morphs, thinned hair cards, 1024px POT textures)"),
        ("lod2", lod2, "Distance/crowd runtime GLB (skinned skeletal playback, opaque eyes, 512px POT textures)"),
    ):
        digest = sha256_file(lpath)
        lods_meta[lname] = {
            "path": lpath.name,
            "sha256": digest,
            "bytes": int(lpath.stat().st_size),
            "description": desc,
        }
        provenance_assets.append(
            {
                "path": lpath.name,
                "source": f"{character_id}:{src_glb_name}",
                "license": "Apache-2.0",
                "sha256": digest,
            }
        )

    companions_meta = {}
    for cname in copied_companions:
        cpath = out / cname
        digest = sha256_file(cpath)
        companions_meta[cname] = {"path": cname, "sha256": digest, "bytes": int(cpath.stat().st_size)}
        provenance_assets.append(
            {
                "path": cname,
                "source": f"{character_id}:{cname}",
                "license": "Apache-2.0",
                "sha256": digest,
            }
        )

    asset_manifest = {
        "contract_version": contract["contract_version"],
        "character_id": character_id,
        "schema_version": "0.2.0-gnm",
        "units": "metre",
        "lods": lods_meta,
        "companions": companions_meta,
    }
    atomic_write_json(out / "asset.json", asset_manifest)

    provenance = {
        "contract_version": contract["contract_version"],
        "character_id": character_id,
        "release_tier": release_tier,
        "rights": {
            "development": "Apache-2.0 (Google GNM Body v4 + GNM Prediction) + original Thrum assets",
            "editable_delivery": "Commercial editable delivery permitted with Apache-2.0 NOTICE retention",
            "runtime_delivery": "Commercial runtime redistribution permitted with Apache-2.0 NOTICE retention",
            "replay_distribution": "Offline deterministic replay permitted for non-holdout development builds",
        },
        "base_licenses": base_licenses or ["Apache-2.0"],
        "assets": provenance_assets,
    }
    validate_provenance_manifest(provenance)
    atomic_write_json(out / "provenance.json", provenance)
    return {"asset": asset_manifest, "provenance": provenance, "out_dir": str(out)}


def verify_clean_project_package(package_dir: Path) -> dict[str, Any]:
    """Copy ONLY the exported runtime package to an isolated temp project and audit all LODs."""
    src = Path(package_dir)
    with tempfile.TemporaryDirectory(prefix="thrum_clean_project_") as tmp:
        iso = Path(tmp) / "imported_character"
        shutil.copytree(src, iso)

        asset = json.loads((iso / "asset.json").read_text(encoding="utf-8"))
        prov = json.loads((iso / "provenance.json").read_text(encoding="utf-8"))
        validate_provenance_manifest(prov)

        reasons: list[str] = []
        lod_reports: dict[str, Any] = {}
        for lname, meta in asset["lods"].items():
            lp = iso / meta["path"]
            actual_sha = sha256_file(lp)
            if actual_sha != meta["sha256"]:
                reasons.append(f"{lname}: SHA-256 mismatch ({actual_sha} != {meta['sha256']})")
            glb_rep = audit_glb(lp, check_blender_three_reload=(lname == "lod0"))
            bud_rep = audit_glb_textures_and_morph_budget(lp, max_texture_size=2048, max_body_morphs=96)
            use_bounds: Path | None = None
            aabb_path = iso / "custom_aabb.json"
            if lname == "lod0" and aabb_path.is_file():
                try:
                    if json.loads(aabb_path.read_text(encoding="utf-8")).get("assetSHA256") == actual_sha:
                        use_bounds = aabb_path
                except Exception:
                    use_bounds = None
            god_rep = audit_godot_glb(lp, bounds_path=use_bounds) if find_godot_binary() is not None else None
            if not glb_rep["passed"]:
                reasons.extend([f"{lname}.glb: {r}" for r in glb_rep["reasons"]])
            if not bud_rep["passed"]:
                reasons.extend([f"{lname}.budget: {r}" for r in bud_rep["reasons"]])
            if god_rep is not None and not god_rep["passed"]:
                reasons.extend([f"{lname}.godot: {r}" for r in god_rep.get("reasons", [])])
            lod_reports[lname] = {
                "file_size_mb": glb_rep["structure"]["file_size_mb"],
                "vertices": glb_rep["structure"]["total_vertices"],
                "triangles": glb_rep["structure"]["total_triangles"],
                "draw_calls": glb_rep["structure"]["draw_calls"],
                "body_morphs": bud_rep["body_morph_targets"],
                "texture_rgba_mb": glb_rep["structure"]["estimated_texture_rgba_mb"],
                "animation_count": glb_rep["structure"]["animation_count"],
                "validator_passed": glb_rep["validator"]["passed"],
                "godot_passed": god_rep["passed"] if god_rep else None,
            }

        return {
            "passed": len(reasons) == 0,
            "reasons": reasons,
            "thrum_cook_available": find_thrum_cook_binary() is not None,
            "lods": lod_reports,
        }
