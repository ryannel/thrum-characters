"""End-to-end GLB likeness & realism evaluator + POC Anchor Floor comparator.

Supports ANY GLB (head-only POC GLB, full-body GNM GLB, or CC0 control GLB) and
ANY pluggable reference image set (known camera OR automatic silhouette camera solve).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ...controls.known_geometry import _build_lighting, camera_matrices_from_orbit
from ...receipts import atomic_write_json, sha256_file
from .camera_solve import CameraEstimate, extract_foreground_mask, solve_orbit_camera_from_silhouette
from .metrics import (
    DEFAULT_LIKENESS_THRESHOLDS,
    measure_ear_likeness,
    measure_facial_landmarks_glr,
    measure_glb_texel_density,
    measure_perceptual_identity,
    measure_silhouette_contour,
    measure_surface_fidelity,
)
from .plates import save_view_diagnostic_plate


_HAIR_HIDE_TOKENS = ("hair", "strand", "card", "cap", "groom")
_HEAD_CLOTHING_HIDE_TOKENS = (
    "collar",
    "zipper",
    "piping",
    "canvas",
    "knit",
    "trouser",
    "jacket",
    "boot",
    "hands",
    "shirt",
    "shoe",
    "coat",
    "sleeve",
    "cloth",
)


def _should_hide_mesh(name: str, *, region_mode: str, hide_hair: bool) -> bool:
    lname = name.lower()
    if any(k in lname for k in ("icosphere", "widget", "chair")):
        return True
    if hide_hair and any(k in lname for k in _HAIR_HIDE_TOKENS):
        return True
    if hide_hair and region_mode == "head" and any(k in lname for k in _HEAD_CLOTHING_HIDE_TOKENS):
        return True
    return False


def _extract_scene_mesh_arrays(bpy, *, region_mode: str = "full", hide_hair: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract evaluated world-space vertices & triangles from imported GLB for fast camera solving.

    Returns `(verts, tris, bbox_min, bbox_max)` in Blender Z-up coordinates.
    """
    deps = bpy.context.evaluated_depsgraph_get()
    all_v = []
    all_f = []
    offset = 0
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        if _should_hide_mesh(obj.name, region_mode=region_mode, hide_hair=hide_hair):
            continue
        eval_obj = obj.evaluated_get(deps)
        mesh = eval_obj.to_mesh()
        mesh.calc_loop_triangles()
        mw = eval_obj.matrix_world
        verts = np.array([list(mw @ v.co) for v in mesh.vertices], dtype=np.float64)
        tris = np.array([list(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
        eval_obj.to_mesh_clear()
        if len(verts) == 0 or len(tris) == 0:
            continue
        all_v.append(verts)
        all_f.append(tris + offset)
        offset += len(verts)

    if not all_v:
        raise RuntimeError("No renderable mesh objects found in GLB")
    verts_all = np.vstack(all_v)
    tris_all = np.vstack(all_f)

    # Optionally isolate the head/neck region (~top 20% of body height) when evaluating a full-body GLB against head portraits.
    z_min, z_max = float(verts_all[:, 2].min()), float(verts_all[:, 2].max())
    height_m = z_max - z_min
    if region_mode == "head" and height_m > 0.65:
        head_cut = z_max - 0.30  # top 300 mm covers full head + neck
        keep_t = verts_all[tris_all, 2].mean(axis=1) >= head_cut
        head_tris = tris_all[keep_t]
        if len(head_tris) > 100:
            uniq, inv = np.unique(head_tris, return_inverse=True)
            verts_sub = verts_all[uniq]
            tris_sub = inv.reshape(-1, 3).astype(np.int32)
            return verts_sub, tris_sub, verts_sub.min(axis=0), verts_sub.max(axis=0)

    return verts_all, tris_all, verts_all.min(axis=0), verts_all.max(axis=0)


def _render_matched_lit_and_clay(
    bpy,
    scene,
    cam_obj,
    cam_est: CameraEstimate,
    *,
    width: int,
    height: int,
    tmp_dir: Path,
    view_name: str,
    samples: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render matched RGBA Lit pass and Clay pass from exact solved/known orbit camera."""
    from mathutils import Matrix

    cam_info = camera_matrices_from_orbit(
        target=np.asarray(cam_est.target_blender_m, dtype=np.float64),
        azimuth_deg=cam_est.azimuth_deg,
        elevation_deg=cam_est.elevation_deg,
        distance_m=cam_est.distance_m,
        focal_mm=cam_est.focal_mm,
        sensor_width_mm=36.0,
        width=width,
        height=height,
        blender_to_gltf_3x3=np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float),
    )
    cam_obj.data.lens = cam_est.focal_mm
    cam_obj.data.sensor_width = 36.0
    cam_obj.data.sensor_fit = "HORIZONTAL"
    cam_obj.matrix_world = Matrix(cam_info["cam_to_world_blender_4x4"])

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.cycles.samples = int(samples)
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    # Rebuild neutral soft studio lighting aimed at the camera target
    for o in list(scene.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)
    _build_lighting(bpy, scene, np.asarray(cam_est.target_blender_m, dtype=np.float64), "neutral_soft")

    # 1. Lit pass (preserving imported PBR materials)
    lit_path = tmp_dir / f"{view_name}_lit.png"
    scene.render.filepath = str(lit_path)
    bpy.ops.render.render(write_still=True)
    lit_rgba = np.asarray(Image.open(lit_path).convert("RGBA"), dtype=np.uint8)
    alpha_mask = lit_rgba[:, :, 3] > 127
    # Composite over neutral grey backdrop (218, 218, 218) so face detector sees clean studio contrast
    a_f = (lit_rgba[:, :, 3:4].astype(np.float32) / 255.0)
    lit_rgb = np.clip(lit_rgba[:, :, :3].astype(np.float32) * a_f + 218.0 * (1.0 - a_f), 0, 255).astype(np.uint8)

    # 2. Clay pass (temporary neutral clay material override to verify pure geometry)
    clay_mat = bpy.data.materials.get("_LikenessClay") or bpy.data.materials.new("_LikenessClay")
    clay_mat.use_nodes = True
    bsdf = clay_mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.58, 0.56, 0.54, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.52

    saved_mats = {}
    saved_hide = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if "cornea" in obj.name.lower():
            saved_hide[obj.name] = obj.hide_render
            obj.hide_render = True
            continue
        saved_mats[obj.name] = list(obj.data.materials)
        obj.data.materials.clear()
        obj.data.materials.append(clay_mat)

    clay_path = tmp_dir / f"{view_name}_clay.png"
    scene.render.filepath = str(clay_path)
    bpy.ops.render.render(write_still=True)
    clay_rgba = np.asarray(Image.open(clay_path).convert("RGBA"), dtype=np.uint8)
    ca_f = clay_rgba[:, :, 3:4].astype(np.float32) / 255.0
    clay_rgb = np.clip(clay_rgba[:, :, :3].astype(np.float32) * ca_f + 165.0 * (1.0 - ca_f), 0, 255).astype(np.uint8)

    # Restore original materials and visibility
    for name, mats in saved_mats.items():
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.data.materials.clear()
            for m in mats:
                obj.data.materials.append(m)
    for name, hv in saved_hide.items():
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.hide_render = hv

    return lit_rgb, clay_rgb, alpha_mask


def evaluate_glb_likeness(
    subject_id: str,
    glb_path: Path,
    view_specs: list[dict[str, Any]],
    *,
    out_dir: Path,
    region_mode: str = "head",  # "head" or "full"
    hide_hair_for_bare_refs: bool = False,
    ipd_mm: float = 62.5,
    reference_height_mm: float | None = None,
    glr_preset: str = "vit_large",
    render_res: int = 640,
    samples: int = 24,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run the full Likeness & Realism Suite on any GLB across arbitrary multi-view references.

    Each entry in `view_specs` is a dict:
      - `view_name`: str (e.g. `"front"`, `"obliqueLeft"`, `"east"`, `"rear"`)
      - `image_path`: Path or str to reference image
      - `view_kind`: `"front" | "oblique" | "profile" | "rear" | "full_body"`
      - `nominal_azimuth_deg`: float (Blender convention: 0=front, +45=left45, +90=left90/east, -90=west, 180=rear)
      - `nominal_elevation_deg`: float (default 0.0)
      - `mask_path`: optional Path to explicit foreground mask PNG
      - `known_camera`: optional dict with exact `{azimuth_deg, elevation_deg, distance_m, focal_mm, target_blender_m}`
    """
    import bpy

    th = thresholds or DEFAULT_LIKENESS_THRESHOLDS
    glb = Path(glb_path).resolve()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp_dir = out / "tmp"
    tmp_dir.mkdir(exist_ok=True)

    # 1. Measure actual GLB UV face texel density directly from the binary GLB.
    texel_rep = measure_glb_texel_density(glb)

    # 2. Import GLB into clean headless Cycles scene.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.view_settings.view_transform = "AgX"

    bpy.ops.import_scene.gltf(filepath=str(glb))

    # Optionally hide hair/cap (and collar/jacket in head mode) when comparing against bald reference portraits.
    if hide_hair_for_bare_refs:
        for obj in bpy.data.objects:
            if obj.type == "MESH" and _should_hide_mesh(obj.name, region_mode=region_mode, hide_hair=True):
                obj.hide_render = True

    # Ensure neutral bind pose (frame 0 or rest pose) for neutral reference comparison.
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE" and obj.data:
            obj.data.pose_position = "REST"
    bpy.context.view_layer.update()

    verts_bl, tris_bl, bmin, bmax = _extract_scene_mesh_arrays(
        bpy, region_mode=region_mode, hide_hair=hide_hair_for_bare_refs
    )
    center = 0.5 * (bmin + bmax)
    span_z = float(bmax[2] - bmin[2])
    default_dist = max(0.45, span_z * 3.1)
    eff_height_mm = reference_height_mm if reference_height_mm is not None else (span_z * 1000.0)

    cam_data = bpy.data.cameras.new("LikenessCam")
    cam_obj = bpy.data.objects.new("LikenessCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    view_reports: dict[str, Any] = {}
    plate_paths: dict[str, str] = {}
    all_reasons: list[str] = []

    for spec in view_specs:
        vname = str(spec["view_name"])
        vkind = str(spec.get("view_kind", "front"))
        img_path = Path(spec["image_path"])
        ref_pil = Image.open(img_path)
        ref_raw = np.asarray(ref_pil, dtype=np.uint8)
        ref_rgb = np.asarray(ref_pil.convert("RGB"), dtype=np.uint8)

        exp_mask = None
        if spec.get("mask_path") and Path(spec["mask_path"]).is_file():
            exp_mask = np.asarray(Image.open(spec["mask_path"]).convert("L"), dtype=np.uint8)
        ref_mask = extract_foreground_mask(ref_raw, explicit_mask=exp_mask)

        # Resize render target preserving reference aspect ratio
        rh, rw = ref_rgb.shape[:2]
        scale = render_res / float(max(rh, rw))
        ren_w = max(128, int(round(rw * scale)))
        ren_h = max(128, int(round(rh * scale)))
        ref_rgb_eval = cv2.resize(ref_rgb, (ren_w, ren_h), interpolation=cv2.INTER_AREA)
        ref_mask_eval = (
            cv2.resize(ref_mask.astype(np.uint8) * 255, (ren_w, ren_h), interpolation=cv2.INTER_NEAREST) > 127
        )

        # Solve or apply exact camera
        if spec.get("known_camera"):
            kc = spec["known_camera"]
            cam_est = CameraEstimate(
                view_name=vname,
                mode="known",
                azimuth_deg=float(kc["azimuth_deg"]),
                elevation_deg=float(kc.get("elevation_deg", 0.0)),
                roll_deg=0.0,
                distance_m=float(kc["distance_m"]),
                focal_mm=float(kc.get("focal_mm", 85.0)),
                target_blender_m=tuple(float(x) for x in kc["target_blender_m"]),
                nominal_azimuth_deg=float(kc["azimuth_deg"]),
                angle_drift_deg=0.0,
                silhouette_iou=1.0,
            )
        else:
            if region_mode == "head":
                az_span = 5.0 if vkind == "front" else (16.0 if vkind == "oblique" else 14.0)
                el_span = 6.0 if vkind == "front" else 10.0
                b_crop = 0.84
            else:
                az_span = 28.0
                el_span = 16.0
                b_crop = None
            cam_est = solve_orbit_camera_from_silhouette(
                verts_bl,
                tris_bl,
                ref_mask_eval,
                view_name=vname,
                initial_target=center,
                nominal_azimuth_deg=float(spec.get("nominal_azimuth_deg", 0.0)),
                nominal_elevation_deg=float(spec.get("nominal_elevation_deg", 0.0)),
                initial_distance_m=float(spec.get("initial_distance_m", default_dist)),
                focal_mm=float(spec.get("focal_mm", 85.0)),
                search_azimuth_span_deg=float(spec.get("search_azimuth_span_deg", az_span)),
                search_elevation_span_deg=float(spec.get("search_elevation_span_deg", el_span)),
                bottom_crop_frac=b_crop,
            )

        lit_rgb, clay_rgb, ren_mask = _render_matched_lit_and_clay(
            bpy, scene, cam_obj, cam_est, width=ren_w, height=ren_h, tmp_dir=tmp_dir, view_name=vname, samples=samples
        )

        # For auto-solved head front/oblique views, do one fast GLR-landmark camera refinement
        # so arbitrary shoulder/neck framing differences never offset head scale or vertical centering.
        if (
            not spec.get("known_camera")
            and region_mode == "head"
            and vkind in ("front", "oblique")
        ):
            pre_glr = measure_facial_landmarks_glr(ref_rgb_eval, lit_rgb, ipd_mm=ipd_mm, preset=glr_preset)
            if pre_glr.get("detected"):
                s_ratio = float(pre_glr["alignment_scale_ratio"])
                ref_pts = pre_glr["_ref_coords"]
                ren_pts = pre_glr["_render_coords"]
                # Use core interior face centroid (eyes + nose + lips) to center camera cleanly.
                core_idx = []
                for rk in ("eyes", "nose", "lips"):
                    core_idx.extend(pre_glr["_regions"].get(rk, []).tolist())
                if len(core_idx) >= 20:
                    c_ref = np.median(ref_pts[core_idx], axis=0)
                    c_ren = np.median(ren_pts[core_idx], axis=0)
                else:
                    c_ref = np.median(ref_pts, axis=0)
                    c_ren = np.median(ren_pts, axis=0)
                shift_px = float(np.linalg.norm(c_ren - c_ref))
                if abs(s_ratio - 1.0) > 0.02 or shift_px > 3.0:
                    # Exact closed-form pinhole target+distance update so core facial centroid projects onto c_ref.
                    old_dist = float(cam_est.distance_m)
                    new_dist = float(old_dist / np.clip(s_ratio, 0.72, 1.45))
                    fx = (cam_est.focal_mm / 36.0) * float(ren_w)
                    cx_img, cy_img = ren_w * 0.5, ren_h * 0.5
                    dx_world = ((float(c_ren[0]) - cx_img) * old_dist - (float(c_ref[0]) - cx_img) * new_dist) / fx
                    dz_world = (-(float(c_ren[1]) - cy_img) * old_dist + (float(c_ref[1]) - cy_img) * new_dist) / fx
                    az_r = math.radians(cam_est.azimuth_deg)
                    right_v = np.array([math.cos(az_r), math.sin(az_r), 0.0])
                    up_v = np.array([0.0, 0.0, 1.0])
                    new_tgt = np.asarray(cam_est.target_blender_m, dtype=np.float64) + right_v * dx_world + up_v * dz_world
                    cam_est = CameraEstimate(
                        view_name=cam_est.view_name,
                        mode="solved_silhouette+landmarks",
                        azimuth_deg=cam_est.azimuth_deg,
                        elevation_deg=cam_est.elevation_deg,
                        roll_deg=0.0,
                        distance_m=new_dist,
                        focal_mm=cam_est.focal_mm,
                        target_blender_m=(float(new_tgt[0]), float(new_tgt[1]), float(new_tgt[2])),
                        nominal_azimuth_deg=cam_est.nominal_azimuth_deg,
                        angle_drift_deg=cam_est.angle_drift_deg,
                        silhouette_iou=cam_est.silhouette_iou,
                    )
                    lit_rgb, clay_rgb, ren_mask = _render_matched_lit_and_clay(
                        bpy, scene, cam_obj, cam_est, width=ren_w, height=ren_h, tmp_dir=tmp_dir, view_name=vname, samples=samples
                    )

        # In head mode, mask out the arbitrary bottom neck/collar crop band (<18% bottom) so
        # silhouette error reflects head/jaw/chin/ear geometry rather than shoulder framing differences.
        sil_ref_mask = ref_mask_eval.copy()
        sil_ren_mask = ren_mask.copy()
        if region_mode == "head":
            cut_y = int(round(ren_h * 0.82))
            sil_ref_mask[cut_y:, :] = False
            sil_ren_mask[cut_y:, :] = False

        sil_rep = measure_silhouette_contour(sil_ref_mask, sil_ren_mask, reference_height_mm=eff_height_mm)

        glr_rep: dict[str, Any] = {"detected": False}
        surf_rep: dict[str, Any] = {"available": False}
        ident_rep: dict[str, Any] = {}
        if vkind in ("front", "oblique"):
            glr_rep = measure_facial_landmarks_glr(ref_rgb_eval, lit_rgb, ipd_mm=ipd_mm, preset=glr_preset)
            surf_rep = measure_surface_fidelity(ref_rgb_eval, lit_rgb, glr_result=glr_rep, ipd_mm=ipd_mm)
            ident_rep = measure_perceptual_identity(ref_rgb_eval, lit_rgb, glr_result=glr_rep)

        ear_rep = measure_ear_likeness(
            ref_rgb_eval, lit_rgb, ref_mask_eval, ren_mask, view_kind=vkind, glr_result=glr_rep
        )

        # Evaluate calibrated wiggle-room pass/fail reasons for this view
        v_reasons: list[str] = []
        if vkind == "front":
            if sil_rep["iou"] < th["front_silhouette_iou_min"]:
                v_reasons.append(f"front silhouette IoU {sil_rep['iou']:.3f} < {th['front_silhouette_iou_min']}")
            if sil_rep["contour_p90_pct_h"] > th["front_contour_p90_max_pct_h"]:
                v_reasons.append(f"front contour p90 {sil_rep['contour_p90_pct_h']:.2f}%H > {th['front_contour_p90_max_pct_h']}%H")
            if glr_rep.get("detected"):
                if glr_rep["overall_shape_median_mm"] > th["landmarks_front_median_mm_max"]:
                    v_reasons.append(f"front GLR729 med {glr_rep['overall_shape_median_mm']:.2f} mm > {th['landmarks_front_median_mm_max']} mm")
                if glr_rep["overall_shape_p90_mm"] > th["landmarks_front_p90_mm_max"]:
                    v_reasons.append(f"front GLR729 p90 {glr_rep['overall_shape_p90_mm']:.2f} mm > {th['landmarks_front_p90_mm_max']} mm")
            if ear_rep.get("glr_ear_shape_median_mm") is not None and ear_rep["glr_ear_shape_median_mm"] > th["ear_median_mm_max"]:
                v_reasons.append(f"ear med {ear_rep['glr_ear_shape_median_mm']:.2f} mm > {th['ear_median_mm_max']} mm")
            if surf_rep.get("available"):
                if surf_rep["fine_sharpness_ratio_median"] < th["fine_sharpness_ratio_min"]:
                    v_reasons.append(f"fine skin sharpness {surf_rep['fine_sharpness_ratio_median']:.3f} < {th['fine_sharpness_ratio_min']}")
                if surf_rep["meso_sharpness_ratio_median"] < th["meso_sharpness_ratio_min"]:
                    v_reasons.append(f"meso skin sharpness {surf_rep['meso_sharpness_ratio_median']:.3f} < {th['meso_sharpness_ratio_min']}")
            if ident_rep.get("perceptual_score") is not None and ident_rep["perceptual_score"] < th["perceptual_identity_min"]:
                v_reasons.append(f"perceptual identity {ident_rep['perceptual_score']:.3f} < {th['perceptual_identity_min']}")
        elif vkind == "oblique":
            if sil_rep["iou"] < th["other_silhouette_iou_min"]:
                v_reasons.append(f"oblique silhouette IoU {sil_rep['iou']:.3f} < {th['other_silhouette_iou_min']}")
            if sil_rep["contour_p90_pct_h"] > th["oblique_contour_p90_max_pct_h"]:
                v_reasons.append(f"oblique contour p90 {sil_rep['contour_p90_pct_h']:.2f}%H > {th['oblique_contour_p90_max_pct_h']}%H")
            if glr_rep.get("detected") and glr_rep["overall_shape_median_mm"] > th["landmarks_oblique_median_mm_max"]:
                v_reasons.append(f"oblique GLR729 med {glr_rep['overall_shape_median_mm']:.2f} mm > {th['landmarks_oblique_median_mm_max']} mm")
        else:
            if sil_rep["iou"] < th["other_silhouette_iou_min"]:
                v_reasons.append(f"{vkind} silhouette IoU {sil_rep['iou']:.3f} < {th['other_silhouette_iou_min']}")
            if sil_rep["contour_p90_pct_h"] > th["profile_contour_p90_max_pct_h"]:
                v_reasons.append(f"{vkind} contour p90 {sil_rep['contour_p90_pct_h']:.2f}%H > {th['profile_contour_p90_max_pct_h']}%H")
            if (
                vkind == "profile"
                and region_mode == "head"
                and ear_rep.get("profile_ear_relief_ratio") is not None
                and ear_rep["profile_ear_relief_ratio"] < th.get("profile_ear_relief_ratio_min", 0.45)
            ):
                v_reasons.append(
                    f"profile ear relief {ear_rep['profile_ear_relief_ratio']:.3f} < {th.get('profile_ear_relief_ratio_min', 0.45)}"
                )

        # Strip internal numpy arrays before JSON serialization
        glr_clean = {k: v for k, v in glr_rep.items() if not k.startswith("_")}
        v_report = {
            "view_name": vname,
            "view_kind": vkind,
            "passed": len(v_reasons) == 0,
            "reasons": v_reasons,
            "camera": {
                "mode": cam_est.mode,
                "azimuth_deg": round(cam_est.azimuth_deg, 2),
                "elevation_deg": round(cam_est.elevation_deg, 2),
                "distance_m": round(cam_est.distance_m, 4),
                "focal_mm": round(cam_est.focal_mm, 2),
                "angle_drift_deg": round(cam_est.angle_drift_deg, 2) if cam_est.angle_drift_deg is not None else None,
            },
            "silhouette": sil_rep,
            "landmarks": glr_clean,
            "ear": ear_rep,
            "surface": surf_rep,
            "identity": ident_rep,
        }
        view_reports[vname] = v_report
        all_reasons.extend([f"{vname}: {r}" for r in v_reasons])

        plate = save_view_diagnostic_plate(
            out / f"plate_{subject_id}_{vname}.png",
            subject_label=subject_id,
            view_name=vname,
            ref_rgb=ref_rgb_eval,
            lit_rgb=lit_rgb,
            clay_rgb=clay_rgb,
            ref_mask=sil_ref_mask,
            render_mask=sil_ren_mask,
            view_report=v_report,
            glr_result=glr_rep if glr_rep.get("detected") else None,
        )
        plate_paths[vname] = str(plate)

    # Check global face UV texel density gate (skip for bare clay controls without textures)
    if texel_rep["primitives"] and texel_rep["face_px_per_mm_median"] < th["face_px_per_mm_min"]:
        all_reasons.append(
            f"GLB face texel density {texel_rep['face_px_per_mm_median']:.2f} px/mm < {th['face_px_per_mm_min']} px/mm"
        )

    report = {
        "subject_id": subject_id,
        "glb": str(glb),
        "glb_sha256": sha256_file(glb),
        "region_mode": region_mode,
        "passed": len(all_reasons) == 0,
        "reasons": all_reasons,
        "texel_density": texel_rep,
        "views": view_reports,
        "plates": plate_paths,
    }
    atomic_write_json(out / f"likeness_report_{subject_id}.json", report)
    return report


def compare_against_floor(
    candidate_report: dict[str, Any],
    floor_report: dict[str, Any],
    *,
    wiggle_mm: float = 0.6,
    wiggle_ratio: float = 0.08,
) -> dict[str, Any]:
    """Compare a candidate build against our earlier POC head floor with explicit wiggle room.

    A candidate fails floor parity if it regresses noticeably below the earlier POC head on
    frontal landmark accuracy, ear accuracy, fine skin sharpness, UV face texel density,
    or perceptual identity similarity.
    """
    reasons: list[str] = []
    deltas: dict[str, Any] = {}

    # 1. Face texel density
    c_px = float(candidate_report.get("texel_density", {}).get("face_px_per_mm_median", 0.0))
    f_px = float(floor_report.get("texel_density", {}).get("face_px_per_mm_median", 0.0))
    deltas["face_px_per_mm"] = {"candidate": c_px, "poc_floor": f_px}
    if f_px > 0 and c_px < f_px * 0.50:
        reasons.append(f"Face UV texel density ({c_px:.2f} px/mm) is less than half of POC floor ({f_px:.2f} px/mm)")

    # 2. Front view comparison
    cv = candidate_report.get("views", {}).get("front", {})
    fv = floor_report.get("views", {}).get("front", {})
    if cv and fv:
        c_lm = cv.get("landmarks", {}).get("overall_shape_median_mm")
        f_lm = fv.get("landmarks", {}).get("overall_shape_median_mm")
        if c_lm is not None and f_lm is not None:
            deltas["front_glr_median_mm"] = {"candidate": c_lm, "poc_floor": f_lm}
            if c_lm > f_lm + wiggle_mm:
                reasons.append(f"Front GLR729 error ({c_lm:.2f} mm) worse than POC floor ({f_lm:.2f} mm + {wiggle_mm} mm wiggle)")

        c_ear = cv.get("ear", {}).get("glr_ear_shape_median_mm")
        f_ear = fv.get("ear", {}).get("glr_ear_shape_median_mm")
        if c_ear is not None and f_ear is not None:
            deltas["front_ear_median_mm"] = {"candidate": c_ear, "poc_floor": f_ear}
            if c_ear > f_ear + wiggle_mm * 1.5:
                reasons.append(f"Ear landmark error ({c_ear:.2f} mm) worse than POC floor ({f_ear:.2f} mm)")

        c_fine = cv.get("surface", {}).get("fine_sharpness_ratio_median")
        f_fine = fv.get("surface", {}).get("fine_sharpness_ratio_median")
        if c_fine is not None and f_fine is not None:
            deltas["front_fine_sharpness"] = {"candidate": c_fine, "poc_floor": f_fine}
            if c_fine < f_fine - wiggle_ratio * 2.0:
                reasons.append(f"Fine skin sharpness ({c_fine:.3f}) regressed vs POC floor ({f_fine:.3f})")

        c_id = cv.get("identity", {}).get("perceptual_score")
        f_id = fv.get("identity", {}).get("perceptual_score")
        if c_id is not None and f_id is not None:
            deltas["front_perceptual_identity"] = {"candidate": c_id, "poc_floor": f_id}
            if c_id < f_id - wiggle_ratio:
                reasons.append(f"Perceptual identity ({c_id:.3f}) regressed vs POC floor ({f_id:.3f})")

    return {
        "passed_poc_floor": len(reasons) == 0,
        "reasons": reasons,
        "deltas": deltas,
    }
