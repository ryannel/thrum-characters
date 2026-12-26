"""Export interactive multi-stage Sculpt Inspector bundles for `web/sculpt.html`.

Packages any sculpted character (whole-body control or real dev cast) into
`web/public/sculpt-inspector/<subject_id>/` containing:
- `sculpt.glb`: single lightweight GLB with morph targets for every sculpt stage
  (`template` -> `stage_a` -> `B1_front_lock` -> `B2_profile_lock` -> `B3_oblique_rear_refine`),
  enabling instant 60 FPS stage switching, smooth scrubbing, and live per-stage mm delta heatmaps.
- `refs/`: per-view `photo`, `normal`, `depth`, `mask`, and 5-panel diagnostic `plate` images.
- `ground_truth.glb` (when available on known-geometry controls) for live 3D ghost comparison.
- `manifest.json`: cameras, stage progression stats, per-view Likeness Suite diagnostics,
  deformation gate, and 3D ground-truth breakdown.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from ..controls.known_geometry import camera_matrices_from_orbit
from ..gnm.body_adapter import GNMBodyAdapter
from ..receipts import atomic_write_json
from ..verify.likeness.camera_solve import extract_foreground_mask
from .lbs_torch import DifferentiableGNMBody
from .ray_lock_solver import SculptResult


STAGE_ORDER = [
    ("template", "0. Template", "Unfitted GNM Body v4 canonical template"),
    ("stage_a", "1. Parametric + Bundle", "Global proportions, skeletal scale, A-pose & coherent multi-view cameras"),
    ("B1_front_lock", "2. + Front Lock", "Front 729-landmark & silhouette ray lock"),
    ("B2_profile_lock", "3. + Profile Lock", "Side profile depth refinement along locked front rays"),
    ("B3_oblique_rear_refine", "4. + Oblique / Rear", "Final 3/4 & rear refinement within calibrated wiggle room"),
]


def _render_gt_normal_and_depth(
    gt_glb: Path,
    cameras: dict[str, dict[str, Any]],
    out_refs_dir: Path,
    *,
    width_default: int = 512,
) -> dict[str, dict[str, str]]:
    """Render exact camera-space Normal PNG and linear Z-Depth PNG from a ground-truth GLB."""
    import bpy
    from mathutils import Matrix

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Raw"

    bpy.ops.import_scene.gltf(filepath=str(gt_glb))

    # Build camera-space Normal shader: maps camera-space N in [-1,1] -> RGB [0,1]
    norm_mat = bpy.data.materials.new("_RefNormalMat")
    norm_mat.use_nodes = True
    nt = norm_mat.node_tree
    nt.nodes.clear()
    n_geom = nt.nodes.new("ShaderNodeNewGeometry")
    n_xform = nt.nodes.new("ShaderNodeVectorTransform")
    n_xform.vector_type = "NORMAL"
    n_xform.convert_from = "WORLD"
    n_xform.convert_to = "CAMERA"
    n_map = nt.nodes.new("ShaderNodeVectorMath")
    n_map.operation = "MULTIPLY_ADD"
    n_map.inputs[1].default_value = (0.5, 0.5, 0.5)
    n_map.inputs[2].default_value = (0.5, 0.5, 0.5)
    n_emit = nt.nodes.new("ShaderNodeEmission")
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(n_geom.outputs["Normal"], n_xform.inputs["Vector"])
    nt.links.new(n_xform.outputs["Vector"], n_map.inputs[0])
    nt.links.new(n_map.outputs["Vector"], n_emit.inputs["Color"])
    nt.links.new(n_emit.outputs["Emission"], n_out.inputs["Surface"])

    # Build Camera-Z linear Depth shader (normalized around camera distance ± 0.45 m)
    depth_mat = bpy.data.materials.new("_RefDepthMat")
    depth_mat.use_nodes = True
    dt = depth_mat.node_tree
    dt.nodes.clear()
    d_cam = dt.nodes.new("ShaderNodeCameraData")
    d_map = dt.nodes.new("ShaderNodeMapRange")
    d_map.clamp = True
    d_map.inputs["From Min"].default_value = 0.4
    d_map.inputs["From Max"].default_value = 1.4
    d_map.inputs["To Min"].default_value = 1.0  # closer = brighter
    d_map.inputs["To Max"].default_value = 0.08
    d_emit = dt.nodes.new("ShaderNodeEmission")
    d_out = dt.nodes.new("ShaderNodeOutputMaterial")
    dt.links.new(d_cam.outputs["View Z Depth"], d_map.inputs["Value"])
    dt.links.new(d_map.outputs["Result"], d_emit.inputs["Color"])
    dt.links.new(d_emit.outputs["Emission"], d_out.inputs["Surface"])

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    cam_data = bpy.data.cameras.new("RefMapCam")
    cam_obj = bpy.data.objects.new("RefMapCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    out_refs_dir.mkdir(parents=True, exist_ok=True)
    result_paths: dict[str, dict[str, str]] = {}

    for vname, c in cameras.items():
        rw = int(c.get("width", width_default))
        rh = int(c.get("height", width_default))
        ci = camera_matrices_from_orbit(
            target=np.asarray(c["target_blender_m"], dtype=np.float64),
            azimuth_deg=float(c["azimuth_deg"]),
            elevation_deg=float(c.get("elevation_deg", 0.0)),
            distance_m=float(c["distance_m"]),
            focal_mm=float(c.get("focal_mm", c.get("focal_length_mm", 85.0))),
            sensor_width_mm=36.0,
            width=rw,
            height=rh,
            blender_to_gltf_3x3=np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float),
        )
        cam_obj.data.lens = float(c.get("focal_mm", c.get("focal_length_mm", 85.0)))
        cam_obj.data.sensor_width = 36.0
        cam_obj.data.sensor_fit = "HORIZONTAL"
        cam_obj.matrix_world = Matrix(ci["cam_to_world_blender_4x4"])
        scene.render.resolution_x = rw
        scene.render.resolution_y = rh
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"

        # 1. Normal map
        for o in meshes:
            o.data.materials.clear()
            o.data.materials.append(norm_mat)
        np_path = out_refs_dir / f"{vname}_normal.png"
        scene.render.filepath = str(np_path)
        bpy.ops.render.render(write_still=True)

        # 2. Depth map (adaptive near/far around camera distance)
        dist = float(c["distance_m"])
        half_span = 0.22 if dist < 1.3 else 0.55
        d_map.inputs["From Min"].default_value = max(0.1, dist - half_span)
        d_map.inputs["From Max"].default_value = dist + half_span
        for o in meshes:
            o.data.materials.clear()
            o.data.materials.append(depth_mat)
        dp_path = out_refs_dir / f"{vname}_depth.png"
        scene.render.filepath = str(dp_path)
        bpy.ops.render.render(write_still=True)

        result_paths[vname] = {
            "normal": f"refs/{vname}_normal.png",
            "depth": f"refs/{vname}_depth.png",
        }
    return result_paths


def _export_multistage_sculpt_glb(
    stage_verts_yup: dict[str, np.ndarray],
    out_glb: Path,
    *,
    pose_rotvecs_64: np.ndarray | None = None,
    root_translation: np.ndarray | None = None,
    neutral_joints_64: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Export one compact GLB with `template` base + morph targets for every sculpt stage."""
    import bpy

    ad = GNMBodyAdapter()
    db = DifferentiableGNMBody(ad) if pose_rotvecs_64 is not None else None

    def _pose_if_needed(verts_yup: np.ndarray) -> np.ndarray:
        if db is None or pose_rotvecs_64 is None:
            return verts_yup
        v_t = torch.tensor(verts_yup, dtype=torch.float32)
        j_t = torch.tensor(
            neutral_joints_64 if neutral_joints_64 is not None else ad.template_joints,
            dtype=torch.float32,
        )
        rv_t = torch.tensor(pose_rotvecs_64, dtype=torch.float32)
        rt_t = torch.tensor(root_translation, dtype=torch.float32) if root_translation is not None else None
        return db.pose_lbs(v_t, j_t, rv_t, root_translation=rt_t).numpy().astype(np.float64)

    ordered_keys = [k for k, _, _ in STAGE_ORDER if k in stage_verts_yup]
    if not ordered_keys:
        raise ValueError("stage_verts_yup has no recognized stage keys")

    posed_stages = {k: _pose_if_needed(stage_verts_yup[k]) for k in ordered_keys}
    base_key = ordered_keys[0]
    base_parts = ad.split_parts(vertices_override=posed_stages[base_key])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    clay_mat = bpy.data.materials.new("SculptInspectorClay")
    clay_mat.use_nodes = True
    bsdf = clay_mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.64, 0.61, 0.58, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.48

    for pname in ("Body", "EyeLeft", "EyeRight", "UpperTeethGums", "LowerTeethGums", "Tongue"):
        p = base_parts[pname]
        pv_bl = np.column_stack([p.vertices[:, 0], -p.vertices[:, 2], p.vertices[:, 1]])
        mesh = bpy.data.meshes.new(pname)
        mesh.from_pydata(pv_bl.tolist(), [], p.quads.tolist())
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
        obj = bpy.data.objects.new(pname, mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.data.materials.append(clay_mat)

        # Add Basis + one shape key per subsequent stage so Three.js can switch/scrub instantaneously!
        obj.shape_key_add(name="Basis", from_mix=False)
        for sk in ordered_keys[1:]:
            sk_verts_yup = posed_stages[sk][p.vertex_indices]
            sk_bl = np.column_stack([sk_verts_yup[:, 0], -sk_verts_yup[:, 2], sk_verts_yup[:, 1]])
            key = obj.shape_key_add(name=sk, from_mix=False)
            key.data.foreach_set("co", sk_bl.astype(np.float32).ravel())
            key.value = 1.0 if sk == ordered_keys[-1] else 0.0

    out = Path(out_glb).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        export_yup=True,
        export_normals=True,
        export_morph=True,
        export_morph_normal=True,
    )

    # Compute exact stage-to-stage displacement statistics (mm) on the skin mesh
    skin_m = ad.vertex_groups["skin"] > 0.5
    stage_meta: list[dict[str, Any]] = []
    prev_k: str | None = None
    for k, label, desc in STAGE_ORDER:
        if k not in posed_stages:
            continue
        entry: dict[str, Any] = {"key": k, "label": label, "description": desc}
        if prev_k is not None:
            d_mm = np.linalg.norm(posed_stages[k][skin_m] - posed_stages[prev_k][skin_m], axis=1) * 1000.0
            nz = d_mm[d_mm > 0.05]
            entry["delta_vs_prev_mm"] = {
                "median": round(float(np.median(nz)) if len(nz) else 0.0, 2),
                "p95": round(float(np.percentile(d_mm, 95)), 2),
                "max": round(float(np.max(d_mm)), 2),
                "moved_vertices": int(len(nz)),
            }
        prev_k = k
        stage_meta.append(entry)
    return stage_meta


def _find_cached_source_maps(subject_id: str, view_name: str, sources_root: Path) -> dict[str, Path | None]:
    """Locate cached normal/depth maps under `sources/<subject_id>/` for a turnaround view."""
    sdir = sources_root / subject_id
    out: dict[str, Path | None] = {"normal": None, "depth": None}
    if not sdir.is_dir():
        return out
    if view_name == "front":
        cand_n = [sdir / "normal.png", sdir / "scan" / "face-normal.png"]
        cand_d = [sdir / "depth.png", sdir / "scan" / "face-depth.png"]
    else:
        cand_n = [sdir / "scan" / f"{view_name}-normal.png", sdir / f"{view_name}-normal.png"]
        cand_d = [sdir / "scan" / f"{view_name}-depth.png", sdir / f"{view_name}-depth.png"]
    for p in cand_n:
        if p.is_file():
            out["normal"] = p
            break
    for p in cand_d:
        if p.is_file():
            out["depth"] = p
            break
    return out


def export_sculpt_inspector_bundle(
    subject_id: str,
    *,
    title: str,
    scope: str,  # "whole_body" | "head"
    sculpt_npz: Path,
    sculpt_json: Path,
    view_specs: list[dict[str, Any]],
    likeness_report_json: Path | None = None,
    ground_truth_glb: Path | None = None,
    ground_truth_3d_errors: dict[str, Any] | None = None,
    sources_root: Path = Path("sources"),
    inspector_root: Path = Path("web/public/sculpt-inspector"),
) -> Path:
    """Build a complete Sculpt Inspector bundle under `web/public/sculpt-inspector/<subject_id>/`."""
    bundle_dir = Path(inspector_root) / subject_id
    refs_dir = bundle_dir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(sculpt_npz, allow_pickle=True)
    smeta = json.loads(Path(sculpt_json).read_text(encoding="utf-8"))
    lik_rep = json.loads(Path(likeness_report_json).read_text(encoding="utf-8")) if likeness_report_json and Path(likeness_report_json).is_file() else {}

    # Gather stage vertex arrays (backwards compatible if older NPZ only has param + sculpted)
    stage_verts: dict[str, np.ndarray] = {}
    for k, _, _ in STAGE_ORDER:
        arr_key = f"stage_verts_{k}"
        if arr_key in npz:
            stage_verts[k] = np.asarray(npz[arr_key], dtype=np.float64)
    if not stage_verts:
        ad = GNMBodyAdapter()
        stage_verts["template"] = ad.template_vertices.copy()
        stage_verts["stage_a"] = np.asarray(npz["neutral_parametric_vertices"], dtype=np.float64)
        stage_verts["B3_oblique_rear_refine"] = np.asarray(npz["neutral_sculpted_vertices"], dtype=np.float64)

    pose_rv = np.asarray(npz["pose_rotvecs_64"], dtype=np.float64) if "pose_rotvecs_64" in npz and scope == "whole_body" else None
    root_t = np.asarray(npz["root_translation"], dtype=np.float64) if "root_translation" in npz and scope == "whole_body" else None
    joints_64 = np.asarray(npz["neutral_joints_64"], dtype=np.float64) if "neutral_joints_64" in npz else None

    stage_meta = _export_multistage_sculpt_glb(
        stage_verts,
        bundle_dir / "sculpt.glb",
        pose_rotvecs_64=pose_rv,
        root_translation=root_t,
        neutral_joints_64=joints_64,
    )

    # Optionally copy ground truth GLB & render exact GT normal/depth reference maps
    gt_maps: dict[str, dict[str, str]] = {}
    has_gt_glb = False
    if ground_truth_glb is not None and Path(ground_truth_glb).is_file():
        shutil.copy2(ground_truth_glb, bundle_dir / "ground_truth.glb")
        has_gt_glb = True
        gt_cam_dict = {}
        for vs in view_specs:
            vn = vs["view_name"]
            cam = vs.get("known_camera") or smeta.get("cameras", {}).get(vn)
            if cam:
                pil = Image.open(vs["image_path"])
                gt_cam_dict[vn] = {**cam, "width": pil.width, "height": pil.height}
        gt_maps = _render_gt_normal_and_depth(Path(ground_truth_glb), gt_cam_dict, refs_dir)

    views_manifest: list[dict[str, Any]] = []
    for vs in view_specs:
        vn = str(vs["view_name"])
        img_src = Path(vs["image_path"])
        photo_dst = refs_dir / f"{vn}_photo.png"
        pil = Image.open(img_src)
        pil.convert("RGB").save(photo_dst)

        # Save clean silhouette mask overlay
        exp_m = np.asarray(Image.open(vs["mask_path"]).convert("L")) if vs.get("mask_path") and Path(vs["mask_path"]).is_file() else None
        fg = extract_foreground_mask(np.asarray(pil), explicit_mask=exp_m)
        Image.fromarray((fg.astype(np.uint8) * 255)).save(refs_dir / f"{vn}_mask.png")

        channels: dict[str, Any] = {
            "photo": f"refs/{vn}_photo.png",
            "mask": f"refs/{vn}_mask.png",
        }
        if vn in gt_maps:
            channels["normal"] = gt_maps[vn]["normal"]
            channels["depth"] = gt_maps[vn]["depth"]
            channels["normal_source"] = "ground_truth"
            channels["depth_source"] = "ground_truth"
        else:
            cached = _find_cached_source_maps(subject_id, vn, sources_root)
            if cached["normal"] is not None:
                shutil.copy2(cached["normal"], refs_dir / f"{vn}_normal.png")
                channels["normal"] = f"refs/{vn}_normal.png"
                channels["normal_source"] = "cached_source"
            if cached["depth"] is not None:
                shutil.copy2(cached["depth"], refs_dir / f"{vn}_depth.png")
                channels["depth"] = f"refs/{vn}_depth.png"
                channels["depth_source"] = "cached_source"

        # Copy 5-panel diagnostic plate if available from likeness report
        plate_src = lik_rep.get("plates", {}).get(vn)
        if plate_src and Path(plate_src).is_file():
            shutil.copy2(plate_src, refs_dir / f"{vn}_plate.png")
            channels["plate"] = f"refs/{vn}_plate.png"

        cam = vs.get("known_camera") or smeta.get("cameras", {}).get(vn) or {}
        # Convert Blender Z-up target [X, Y, Z] -> glTF/Three.js Y-up [X, Z, -Y]
        t_bl = cam.get("target_blender_m", [0.0, 0.0, 1.55 if scope == "head" else 0.85])
        t_gltf = [round(float(t_bl[0]), 5), round(float(t_bl[2]), 5), round(float(-t_bl[1]), 5)]
        cam_entry = {
            "mode": cam.get("mode", "known" if vs.get("known_camera") else "solved"),
            "azimuth_deg": float(cam.get("azimuth_deg", vs.get("nominal_azimuth_deg", 0.0))),
            "elevation_deg": float(cam.get("elevation_deg", vs.get("nominal_elevation_deg", 0.0))),
            "distance_m": float(cam.get("distance_m", 0.72 if scope == "head" else 3.2)),
            "focal_mm": float(cam.get("focal_mm", cam.get("focal_length_mm", 85.0))),
            "target_gltf_m": t_gltf,
            "width": pil.width,
            "height": pil.height,
        }

        views_manifest.append(
            {
                "view_name": vn,
                "label": vs.get("label", vn),
                "view_kind": vs.get("view_kind", "front"),
                "holdout": bool(vs.get("holdout", False)),
                "camera": cam_entry,
                "channels": channels,
                "diagnostics": lik_rep.get("views", {}).get(vn),
            }
        )

    manifest = {
        "subject_id": subject_id,
        "title": title,
        "scope": scope,
        "sculpt_glb": "sculpt.glb",
        "ground_truth_glb": "ground_truth.glb" if has_gt_glb else None,
        "stages": stage_meta,
        "deformation_gate": smeta.get("deformation_gate"),
        "stage_metrics": smeta.get("stage_metrics"),
        "ground_truth_3d_mm": ground_truth_3d_errors,
        "views": views_manifest,
    }
    atomic_write_json(bundle_dir / "manifest.json", manifest)

    # Update top-level inspector index.json
    index_path = Path(inspector_root) / "index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        idx = {"subjects": []}
    subs = [s for s in idx.get("subjects", []) if s.get("subject_id") != subject_id]
    subs.append({"subject_id": subject_id, "title": title, "scope": scope, "manifest": f"{subject_id}/manifest.json"})
    idx["subjects"] = subs
    atomic_write_json(index_path, idx)
    return bundle_dir
