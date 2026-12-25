"""GLB contract audit, Blender .blend hygiene audit, and Blender-vs-Three.js reload check.

Provides pure-Python GLB binary inspection (UV [0,1]^2 / zero-UDIM rule, 4-weight
normalized skinning, morph & texture memory telemetry, draw-call count), Node
Khronos glTF-Validator + Three.js GLTFLoader dense vertex reload audit, and
Blender `.blend` authoring hygiene checks (no GPL Rigify UI scripts, no negative
object scales, 1-segment deform bones).
"""

from __future__ import annotations

import io
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..contract import ROOT, load_contract
from ..receipts import sha256_file
from .geometry import evaluate_reload_gate

GLTF_INSPECT_SCRIPT = Path(__file__).resolve().with_name("gltf_inspect.mjs")
DEFAULT_GODOT_BIN = ROOT / ".cache" / "engine95" / "Godot.app" / "Contents" / "MacOS" / "Godot"

_COMPONENT_DTYPES: dict[int, tuple[np.dtype[Any], bool]] = {
    5120: (np.dtype("<i1"), True),   # BYTE
    5121: (np.dtype("<u1"), True),   # UNSIGNED_BYTE
    5122: (np.dtype("<i2"), True),   # SHORT
    5123: (np.dtype("<u2"), True),   # UNSIGNED_SHORT
    5125: (np.dtype("<u4"), False),  # UNSIGNED_INT
    5126: (np.dtype("<f4"), False),  # FLOAT
}

_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def find_thrum_cook_binary() -> Path | None:
    """Return local Thrum cooker binary (`thrum-cook` or `thrum`) if installed."""
    for env_key in ("THRUM_COOK_BIN", "THRUM_BIN"):
        env = os.environ.get(env_key, "").strip()
        if env and Path(env).is_file():
            return Path(env)
    for name in ("thrum-cook", "thrum"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def find_godot_binary() -> Path | None:
    """Return local Godot 4.8 binary if installed, else None."""
    env = os.environ.get("GODOT_BIN", "").strip()
    if env and Path(env).is_file():
        return Path(env)
    if DEFAULT_GODOT_BIN.is_file():
        return DEFAULT_GODOT_BIN
    return None


def parse_glb_chunks(glb_path: Path) -> tuple[dict[str, Any], bytes]:
    """Parse a GLB 2.0 container into its JSON dict and BIN chunk bytes."""
    raw = Path(glb_path).read_bytes()
    if len(raw) < 20:
        raise ValueError(f"GLB file too short: {glb_path}")
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"Invalid GLB header in {glb_path}: magic={magic!r}, version={version}")
    if total_len > len(raw):
        raise ValueError(f"Truncated GLB file: header={total_len}, actual={len(raw)}")

    offset = 12
    gltf_json: dict[str, Any] | None = None
    bin_chunk = b""
    while offset + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk_data = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:  # BIN
            bin_chunk = chunk_data
    if gltf_json is None:
        raise ValueError(f"GLB missing JSON chunk: {glb_path}")
    return gltf_json, bin_chunk


def _read_accessor(gltf: dict[str, Any], bin_chunk: bytes, accessor_index: int) -> np.ndarray:
    acc = gltf["accessors"][accessor_index]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dtype, norm_capable = _COMPONENT_DTYPES[acc["componentType"]]
    num_comp = _TYPE_COUNTS[acc["type"]]
    count = int(acc["count"])
    byte_offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    elem_bytes = dtype.itemsize * num_comp
    stride = int(bv.get("byteStride") or elem_bytes)

    if stride == elem_bytes:
        arr = np.frombuffer(bin_chunk, dtype=dtype, count=count * num_comp, offset=byte_offset)
        arr = arr.reshape(count, num_comp).astype(np.float64)
    else:
        out = np.empty((count, num_comp), dtype=np.float64)
        for i in range(count):
            pos = byte_offset + i * stride
            out[i] = np.frombuffer(bin_chunk, dtype=dtype, count=num_comp, offset=pos)
        arr = out

    if acc.get("normalized") and norm_capable:
        ct = acc["componentType"]
        if ct == 5121:
            arr = arr / 255.0
        elif ct == 5123:
            arr = arr / 65535.0
        elif ct == 5120:
            arr = np.maximum(arr / 127.0, -1.0)
        elif ct == 5122:
            arr = np.maximum(arr / 32767.0, -1.0)
    return arr


def audit_glb_structure(glb_path: Path, *, uv_tolerance: float = 1.0e-3) -> dict[str, Any]:
    """Audit a GLB's UVs, skin weights, draw calls, morph memory, and textures."""
    path = Path(glb_path)
    gltf, bin_chunk = parse_glb_chunks(path)
    contract = load_contract()
    uv_lo, uv_hi = contract["runtime_uv_rules"]["uv_bounds"]

    reasons: list[str] = []
    draw_calls = 0
    total_vertices = 0
    total_triangles = 0
    morph_target_count = 0
    morph_bytes = 0
    uv_violations: list[dict[str, Any]] = []
    skin_violations: list[dict[str, Any]] = []
    mesh_reports: list[dict[str, Any]] = []

    for m_idx, mesh in enumerate(gltf.get("meshes", [])):
        mesh_name = mesh.get("name", f"mesh_{m_idx}")
        prims = mesh.get("primitives", [])
        for p_idx, prim in enumerate(prims):
            draw_calls += 1
            attrs = prim.get("attributes", {})
            pos_idx = attrs.get("POSITION")
            v_count = int(gltf["accessors"][pos_idx]["count"]) if pos_idx is not None else 0
            if "indices" in prim:
                t_count = int(gltf["accessors"][prim["indices"]]["count"]) // 3
            else:
                t_count = v_count // 3
            total_vertices += v_count
            total_triangles += t_count

            targets = prim.get("targets", [])
            morph_target_count = max(morph_target_count, len(targets))
            for t in targets:
                for attr_name in ("POSITION", "NORMAL", "TANGENT"):
                    if attr_name in t:
                        morph_bytes += v_count * 12

            # Enforce [0, 1]^2 UV bounds (no UDIMs in runtime glTF).
            if "TEXCOORD_0" in attrs:
                uvs = _read_accessor(gltf, bin_chunk, attrs["TEXCOORD_0"])
                if not np.isfinite(uvs).all():
                    msg = f"{mesh_name}[{p_idx}] TEXCOORD_0 contains NaN/Inf"
                    uv_violations.append({"mesh": mesh_name, "primitive": p_idx, "error": msg})
                    reasons.append(msg)
                else:
                    min_uv = uvs.min(axis=0)
                    max_uv = uvs.max(axis=0)
                    if (
                        min_uv[0] < uv_lo - uv_tolerance
                        or min_uv[1] < uv_lo - uv_tolerance
                        or max_uv[0] > uv_hi + uv_tolerance
                        or max_uv[1] > uv_hi + uv_tolerance
                    ):
                        msg = (
                            f"{mesh_name}[{p_idx}] UVs outside [{uv_lo}, {uv_hi}] "
                            f"(min={min_uv.round(4).tolist()}, max={max_uv.round(4).tolist()})"
                        )
                        uv_violations.append(
                            {
                                "mesh": mesh_name,
                                "primitive": p_idx,
                                "min_uv": min_uv.tolist(),
                                "max_uv": max_uv.tolist(),
                            }
                        )
                        reasons.append(msg)

            # Enforce 4-weight normalized skinning when skinned.
            if "WEIGHTS_1" in attrs or "JOINTS_1" in attrs:
                msg = f"{mesh_name}[{p_idx}] uses >4 skinning weights (WEIGHTS_1/JOINTS_1 present)"
                skin_violations.append({"mesh": mesh_name, "primitive": p_idx, "error": msg})
                reasons.append(msg)
            if "WEIGHTS_0" in attrs:
                w = _read_accessor(gltf, bin_chunk, attrs["WEIGHTS_0"])
                if not np.isfinite(w).all() or float(w.min()) < -1.0e-5:
                    msg = f"{mesh_name}[{p_idx}] has negative or non-finite skin weights"
                    skin_violations.append({"mesh": mesh_name, "primitive": p_idx, "error": msg})
                    reasons.append(msg)
                else:
                    sums = w.sum(axis=1)
                    max_dev = float(np.max(np.abs(sums - 1.0)))
                    if max_dev > 2.0e-3:
                        msg = f"{mesh_name}[{p_idx}] skin weights not normalized (max |sum-1|={max_dev:.5f})"
                        skin_violations.append(
                            {"mesh": mesh_name, "primitive": p_idx, "max_sum_deviation": max_dev}
                        )
                        reasons.append(msg)

            mesh_reports.append(
                {
                    "mesh": mesh_name,
                    "primitive": p_idx,
                    "vertices": v_count,
                    "triangles": t_count,
                    "morph_targets": len(targets),
                    "skinned": "WEIGHTS_0" in attrs,
                }
            )

    # Embedded texture residency telemetry.
    texture_rgba_bytes = 0
    images_info: list[dict[str, Any]] = []
    for idx, img in enumerate(gltf.get("images", [])):
        if "bufferView" in img:
            bv = gltf["bufferViews"][img["bufferView"]]
            off = int(bv.get("byteOffset", 0))
            length = int(bv["byteLength"])
            raw_img = bin_chunk[off : off + length]
            with Image.open(io.BytesIO(raw_img)) as pil_im:
                w_px, h_px = pil_im.size
            rgba_bytes = w_px * h_px * 4
            texture_rgba_bytes += rgba_bytes
            images_info.append(
                {
                    "index": idx,
                    "name": img.get("name", f"image_{idx}"),
                    "width": w_px,
                    "height": h_px,
                    "encoded_bytes": length,
                    "rgba_bytes": rgba_bytes,
                }
            )

    skin_joint_counts = [len(s.get("joints", [])) for s in gltf.get("skins", [])]
    return {
        "file": str(path),
        "sha256": sha256_file(path),
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 4),
        "draw_calls": draw_calls,
        "total_vertices": total_vertices,
        "total_triangles": total_triangles,
        "max_morph_targets_per_primitive": morph_target_count,
        "estimated_morph_mb": round(morph_bytes / (1024 * 1024), 4),
        "image_count": len(images_info),
        "estimated_texture_rgba_mb": round(texture_rgba_bytes / (1024 * 1024), 4),
        "skin_joint_counts": skin_joint_counts,
        "animation_count": len(gltf.get("animations", [])),
        "uv_violations": uv_violations,
        "skin_violations": skin_violations,
        "meshes": mesh_reports,
        "images": images_info,
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }


def run_gltf_validator_and_three_inspect(
    glb_path: Path,
    *,
    dump_verts_path: Path | None = None,
    bounds_out_path: Path | None = None,
) -> dict[str, Any]:
    """Run Khronos glTF-Validator + Three.js GLTFLoader inspection via Node."""
    cmd = ["node", str(GLTF_INSPECT_SCRIPT), str(Path(glb_path).resolve())]
    if dump_verts_path is not None:
        cmd.extend(["--dump-verts", str(Path(dump_verts_path).resolve())])
    if bounds_out_path is not None:
        cmd.extend(["--bounds-out", str(Path(bounds_out_path).resolve())])
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"gltf_inspect.mjs failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return json.loads(proc.stdout)


def _extract_blender_glb_world_vertices(glb_path: Path) -> np.ndarray:
    """Import a GLB into a clean Blender scene and return all vertices in glTF +Y-up metres.

    Excludes Blender's glTF-importer bone display widgets (`pose_bone.custom_shape`,
    e.g., synthesized 42-vertex Icosphere) so only genuine character mesh vertices
    are compared against Three.js.
    """
    import bpy

    contract = load_contract()
    b2g = np.asarray(contract["coordinates"]["blender_to_gltf_matrix_3x3"], dtype=float)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(Path(glb_path).resolve()))
    bpy.context.view_layer.update()

    # Collect mesh objects used solely as armature bone display widgets.
    bone_widgets: set[Any] = set()
    for obj in bpy.context.scene.objects:
        if obj.type == "ARMATURE" and obj.pose is not None:
            for pb in obj.pose.bones:
                if pb.custom_shape is not None:
                    bone_widgets.add(pb.custom_shape)

    # Collect per-mesh world-space vertices in glTF +Y-up coordinates.
    chunks: list[np.ndarray] = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj in bone_widgets:
            continue
        mesh = obj.data
        verts_bl = np.array([obj.matrix_world @ v.co for v in mesh.vertices], dtype=np.float64)
        chunks.append(verts_bl @ b2g.T)
    if not chunks:
        raise ValueError(f"No mesh objects imported from {glb_path}")
    return np.vstack(chunks)


def audit_glb(
    glb_path: Path,
    *,
    check_blender_three_reload: bool = True,
    bounds_out_path: Path | None = None,
) -> dict[str, Any]:
    """Full GLB audit: binary structure + Khronos validator + optional dense reload check."""
    path = Path(glb_path)
    structure = audit_glb_structure(path)
    reasons = list(structure["reasons"])

    with tempfile.TemporaryDirectory(prefix="thrum_glb_audit_") as tmp_dir:
        verts_f32 = Path(tmp_dir) / "three_verts.f32" if check_blender_three_reload else None
        node_report = run_gltf_validator_and_three_inspect(
            path,
            dump_verts_path=verts_f32,
            bounds_out_path=bounds_out_path,
        )
        if not node_report["validator"]["passed"]:
            v = node_report["validator"]
            reasons.append(
                f"glTF-Validator failed: {v['numErrors']} errors, {v['numWarnings']} warnings"
            )

        reload_report: dict[str, Any] | None = None
        if check_blender_three_reload and verts_f32 is not None and verts_f32.is_file():
            three_verts = np.fromfile(verts_f32, dtype="<f4").reshape(-1, 3).astype(np.float64)
            bl_verts = _extract_blender_glb_world_vertices(path)
            # Check exact index-aligned parity first when vertex counts match; if multi-mesh
            # traversal ordering differs between Blender and Three.js, verify exact bidirectional
            # nearest-vertex correspondence across the full point cloud.
            direct_report = (
                evaluate_reload_gate(bl_verts, three_verts)
                if len(three_verts) == len(bl_verts)
                else None
            )
            if direct_report is not None and direct_report["passed"]:
                reload_report = direct_report
            else:
                from scipy.spatial import cKDTree

                tree_bl = cKDTree(bl_verts)
                d_three_to_bl, _ = tree_bl.query(three_verts, k=1)
                tree_th = cKDTree(three_verts)
                d_bl_to_three, _ = tree_th.query(bl_verts, k=1)
                err_mm = np.concatenate([d_three_to_bl, d_bl_to_three]) * 1000.0
                thresholds = load_contract()["verification_thresholds"]
                p50 = float(np.percentile(err_mm, 50))
                p99 = float(np.percentile(err_mm, 99))
                peak = float(err_mm.max())
                r_reasons: list[str] = []
                if p99 > float(thresholds["dense_reload_p99_mm"]):
                    r_reasons.append(
                        f"p99 bidirectional reload error {p99:.3f} mm exceeds {thresholds['dense_reload_p99_mm']} mm"
                    )
                if peak > float(thresholds["dense_reload_peak_mm"]):
                    r_reasons.append(
                        f"peak bidirectional reload error {peak:.3f} mm exceeds {thresholds['dense_reload_peak_mm']} mm"
                    )
                reload_report = {
                    "mode": "bidirectional_nearest_vertex",
                    "blender_vertex_count": int(len(bl_verts)),
                    "threejs_vertex_count": int(len(three_verts)),
                    "p50_mm": p50,
                    "p99_mm": p99,
                    "peak_mm": peak,
                    "passed": len(r_reasons) == 0,
                    "reasons": r_reasons,
                }
            if not reload_report["passed"]:
                reasons.extend(reload_report["reasons"])

    return {
        "file": str(path),
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "structure": structure,
        "validator": node_report["validator"],
        "threejs": node_report["threejs"],
        "reload": reload_report,
        "thrum_available": find_thrum_cook_binary() is not None,
        "godot_available": find_godot_binary() is not None,
    }


def audit_blend_file(blend_path: Path) -> dict[str, Any]:
    """Audit a Blender authoring master for licence & export hygiene hazards.

    Checks for:
    - Embedded GPL / Rigify `rig_ui` Python text datablocks
    - Negative object scales (which flip normals / break mirror transforms)
    - Multi-segment Bendy Bones (`bbone_segments > 1`) on deform bones
    """
    import bpy

    path = Path(blend_path)
    if not path.is_file():
        raise FileNotFoundError(f"Blend file not found: {path}")

    bpy.ops.wm.open_mainfile(filepath=str(path.resolve()), load_ui=False)
    reasons: list[str] = []

    gpl_texts: list[str] = []
    for txt in bpy.data.texts:
        body = txt.as_string()
        lower = body.lower()
        if (
            "rig_ui" in txt.name.lower()
            or "gnu general public license" in lower
            or "gpl" in lower
            or "spdx-license-identifier: gpl" in lower
        ):
            gpl_texts.append(txt.name)
    if gpl_texts:
        reasons.append(f"Embedded GPL/Rigify text datablocks found: {gpl_texts}")

    negative_scale_objects: list[dict[str, Any]] = []
    for obj in bpy.data.objects:
        sx, sy, sz = (float(obj.scale.x), float(obj.scale.y), float(obj.scale.z))
        if min(sx, sy, sz) <= 0.0:
            negative_scale_objects.append({"name": obj.name, "scale": [sx, sy, sz]})
    if negative_scale_objects:
        reasons.append(
            f"{len(negative_scale_objects)} object(s) have non-positive scale"
        )

    bendy_deform_bones: list[dict[str, Any]] = []
    for arm in bpy.data.armatures:
        for bone in arm.bones:
            if bone.use_deform and getattr(bone, "bbone_segments", 1) > 1:
                bendy_deform_bones.append(
                    {
                        "armature": arm.name,
                        "bone": bone.name,
                        "bbone_segments": int(bone.bbone_segments),
                    }
                )
    if bendy_deform_bones:
        reasons.append(
            f"{len(bendy_deform_bones)} deform bone(s) use multi-segment Bendy Bones (must be 1-segment for glTF)"
        )

    return {
        "file": str(path),
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "gpl_text_datablocks": gpl_texts,
        "negative_scale_objects": negative_scale_objects,
        "bendy_deform_bones": bendy_deform_bones,
    }
