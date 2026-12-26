"""Two-Layer Progressive Ray-Locked Whole-Body + Head + Ear + Hand + Foot Sculpt Solver.

Avoids BOTH historical failure modes:
- Never falls into the `proof/80-surface` 1 mm zero-wiggle-room stall (uses Huber
  calibrated wiggle room on locked views so imperfect AI multi-view turnarounds converge).
- Never falls into the M2 generic-doll trap (moves beyond smooth 100-D PCA via
  Laplacian-regularized multi-view ray-locked sculpting on all 37,105 vertices, with
  explicit ear, hand, and foot local detail preservation + optional 1x hero subdivision).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from ..contract import assert_not_holdout
from ..gnm.body_adapter import GNMBodyAdapter, _kabsch_rigid
from ..receipts import atomic_write_json
from ..verify.geometry import evaluate_deformation_gate
from ..verify.likeness.camera_solve import extract_foreground_mask, solve_orbit_camera_from_silhouette
from ..verify.likeness.metrics import _find_glr_dir, detect_glr_landmarks
from .lbs_torch import (
    DifferentiableGNMBody,
    gnm_yup_to_blender_zup_torch,
    orbit_camera_basis,
    orbit_camera_basis_torch,
    project_blender_pinhole_torch,
)
from .normal_depth import (
    calibrate_depth_irls,
    compute_skin_vertex_normals_torch,
    compute_visible_skin_vertices,
    decode_depth_map,
    decode_normal_map,
    verify_normal_map_sign,
    view_normal_and_depth_loss,
)


@dataclass
class SculptConfig:
    detail_tier: str = "standard"  # "standard" (37k verts) | "hero" (1x Catmull-Clark ~148k quads)
    glr_preset: str = "vit_large"
    work_res: int = 384
    stage_a_steps: int = 160
    stage_b1_front_steps: int = 100
    stage_b2_profile_steps: int = 100
    stage_b3_oblique_steps: int = 85
    fit_pose_alignment: bool = True
    ray_lock_wiggle_px: float = 1.4  # ~0.6-0.9 mm on face / ~4 mm on full body
    laplacian_weight: float = 28.0
    ear_hand_foot_detail_weight: float = 65.0
    edge_length_weight: float = 12.0
    pca_prior_weight: float = 0.015
    normal_weight: float = 24.0
    depth_weight: float = 9.0
    enable_fine_brush: bool = True


@dataclass
class SculptResult:
    subject_id: str
    detail_tier: str
    body_identity: np.ndarray  # (352,)
    neutral_parametric_vertices: np.ndarray  # (37105, 3) Y-up
    neutral_sculpted_vertices: np.ndarray  # (37105, 3) Y-up
    neutral_joints_64: np.ndarray  # (64, 3) Y-up
    pose_rotvecs: dict[str, list[float]]
    cameras: dict[str, dict[str, Any]]
    stage_metrics: dict[str, Any]
    deformation_gate: dict[str, Any]
    stage_vertices: dict[str, np.ndarray] = field(default_factory=dict)


def _build_glr_to_body_index_map(adapter: GNMBodyAdapter, glr_preset: str = "vit_large") -> tuple[np.ndarray, np.ndarray]:
    """Return `(glr_slot_indices, body_vertex_indices)` for all 638 shared facial/ear landmarks."""
    import json

    hm, bm = adapter.compute_head_correspondence()
    h2b = dict(zip(hm.tolist(), bm.tolist()))
    glr_dir = _find_glr_dir(glr_preset)
    meta = json.loads((glr_dir / "metadata.json").read_text(encoding="utf-8"))
    lidx = np.asarray(meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"], dtype=int)
    skin_mask = adapter.vertex_groups["skin"] > 0.5
    slots = []
    bidxs = []
    for s_i, hi in enumerate(lidx):
        bi = h2b.get(int(hi), -1)
        if bi >= 0 and skin_mask[bi]:
            slots.append(s_i)
            bidxs.append(bi)
    return np.asarray(slots, dtype=np.int64), np.asarray(bidxs, dtype=np.int64)


def _compute_mask_sdf_and_boundary(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return signed distance field (positive outside, negative inside) and `(M, 2)` `(u, v)` boundary points."""
    m = mask.astype(bool)
    dist_out = distance_transform_edt(~m).astype(np.float32)
    dist_in = distance_transform_edt(m).astype(np.float32)
    sdf = dist_out - dist_in
    eroded = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    bnd = m & (eroded == 0)
    ys, xs = np.nonzero(bnd)
    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    # Subsample evenly to ~600 boundary pixels for fast bidirectional matching
    if len(pts) > 600:
        step = max(1, len(pts) // 600)
        pts = pts[::step]
    return sdf, pts


def _extract_occluding_silhouette_vertices(
    verts_bl_np: np.ndarray,
    skin_tris: np.ndarray,
    int_edges: np.ndarray,
    adj_faces: np.ndarray,
    cam_pos: np.ndarray,
    *,
    bottom_cut_z: float | None = None,
) -> np.ndarray:
    """Return unique vertex indices lying on the 3D occluding silhouette contour for a camera."""
    v0 = verts_bl_np[skin_tris[:, 0]]
    v1 = verts_bl_np[skin_tris[:, 1]]
    v2 = verts_bl_np[skin_tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fc = (v0 + v1 + v2) / 3.0
    view_dir = cam_pos[None, :] - fc
    front_dot = np.einsum("ij,ij->i", fn, view_dir)

    d0 = front_dot[adj_faces[:, 0]]
    d1 = front_dot[adj_faces[:, 1]]
    sil_edge_mask = (d0 >= 0.0) != (d1 >= 0.0)
    sil_verts = np.unique(int_edges[sil_edge_mask].reshape(-1))
    if bottom_cut_z is not None and len(sil_verts) > 0:
        sil_verts = sil_verts[verts_bl_np[sil_verts, 2] >= bottom_cut_z]
    return sil_verts.astype(np.int64)


def _sample_sdf_bilinear(sdf_t: torch.Tensor, uv: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Differentiably sample `(H, W)` SDF at pixel coordinates `uv (K, 2)`."""
    # grid_sample expects normalized coordinates in [-1, 1] with (x, y) order
    gx = (uv[:, 0] / max(1.0, float(width - 1))) * 2.0 - 1.0
    gy = (uv[:, 1] / max(1.0, float(height - 1))) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
    sampled = F.grid_sample(
        sdf_t.unsqueeze(0).unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.view(-1)


def _prepare_view_observations(
    diff_body: DifferentiableGNMBody,
    view_specs: list[dict[str, Any]],
    *,
    config: SculptConfig,
) -> list[dict[str, Any]]:
    """Precompute masks, SDFs, boundaries, cameras, and `GLR vit_large` landmarks per view."""
    glr_slots, body_lidx = _build_glr_to_body_index_map(diff_body.adapter, config.glr_preset)
    v_tmpl_bl = gnm_yup_to_blender_zup_torch(diff_body.v_tmpl).detach().cpu().numpy()
    skin_v = v_tmpl_bl[diff_body.skin_mask_np]
    full_center = 0.5 * (skin_v.min(axis=0) + skin_v.max(axis=0))
    full_h = float(skin_v[:, 2].max() - skin_v[:, 2].min())
    head_z_cut = float(skin_v[:, 2].max()) - 0.30
    head_tri_keep = v_tmpl_bl[diff_body.skin_triangles_np, 2].mean(axis=1) >= head_z_cut
    head_tris = diff_body.skin_triangles_np[head_tri_keep]
    uniq_h, inv_h = np.unique(head_tris, return_inverse=True)
    head_v_sub = v_tmpl_bl[uniq_h]
    head_f_sub = inv_h.reshape(-1, 3).astype(np.int32)
    head_center = 0.5 * (head_v_sub.min(axis=0) + head_v_sub.max(axis=0))

    obs_list: list[dict[str, Any]] = []
    for spec in view_specs:
        vname = str(spec["view_name"])
        vkind = str(spec.get("view_kind", "front"))
        region = str(spec.get("region_mode", "full"))  # "full" | "head"
        img_pil = Image.open(spec["image_path"])
        raw = np.asarray(img_pil, dtype=np.uint8)
        rgb_full = np.asarray(img_pil.convert("RGB"), dtype=np.uint8)
        exp_mask = None
        if spec.get("mask_path") and Path(spec["mask_path"]).is_file():
            exp_mask = np.asarray(Image.open(spec["mask_path"]).convert("L"), dtype=np.uint8)
        mask_full = extract_foreground_mask(raw, explicit_mask=exp_mask)

        rh, rw = rgb_full.shape[:2]
        scale = config.work_res / float(max(rh, rw))
        w = max(128, int(round(rw * scale)))
        h = max(128, int(round(rh * scale)))
        rgb = cv2.resize(rgb_full, (w, h), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask_full.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127

        # In head portrait mode, ignore the arbitrary bottom shoulder/collar crop edge (<18% bottom).
        bottom_crop_y = int(round(h * 0.82)) if region == "head" else h
        mask_fit = mask.copy()
        if bottom_crop_y < h:
            mask_fit[bottom_crop_y:, :] = False
        sdf_np, bnd_np = _compute_mask_sdf_and_boundary(mask_fit)
        interior_mask_np = cv2.erode(mask_fit.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
        # Drop artificial horizontal cut line pixels at bottom_crop_y - 1
        if bottom_crop_y < h and len(bnd_np) > 0:
            bnd_np = bnd_np[bnd_np[:, 1] < bottom_crop_y - 2]

        # Optional dense camera-space normal map & relative depth map for this view
        normal_np = None
        if spec.get("normal_path") and Path(spec["normal_path"]).is_file():
            n_rgb = np.asarray(Image.open(spec["normal_path"]).convert("RGB"), dtype=np.uint8)
            n_rgb = cv2.resize(n_rgb, (w, h), interpolation=cv2.INTER_AREA)
            normal_np = decode_normal_map(n_rgb, blur_sigma=0.85)
        depth_np = None
        depth_is_gray = False
        if spec.get("depth_path") and Path(spec["depth_path"]).is_file():
            d_rgb = np.asarray(Image.open(spec["depth_path"]).convert("RGB"), dtype=np.uint8)
            d_rgb = cv2.resize(d_rgb, (w, h), interpolation=cv2.INTER_AREA)
            depth_np, depth_is_gray = decode_depth_map(d_rgb, blur_sigma=0.7)

        # Resolve camera: exact known_camera OR automatic silhouette solver.
        if spec.get("known_camera"):
            kc = spec["known_camera"]
            cam_basis = orbit_camera_basis(
                target_bl=np.asarray(kc["target_blender_m"], dtype=np.float64),
                azimuth_deg=float(kc["azimuth_deg"]),
                elevation_deg=float(kc.get("elevation_deg", 0.0)),
                distance_m=float(kc["distance_m"]),
                focal_mm=float(kc.get("focal_mm", 85.0)),
                width=w,
                height=h,
            )
            cam_meta = {
                "mode": "known",
                "azimuth_deg": float(kc["azimuth_deg"]),
                "elevation_deg": float(kc.get("elevation_deg", 0.0)),
                "distance_m": float(kc["distance_m"]),
                "focal_mm": float(kc.get("focal_mm", 85.0)),
                "target_blender_m": [float(x) for x in kc["target_blender_m"]],
            }
        else:
            if region == "head":
                az_span = 5.0 if vkind == "front" else (16.0 if vkind == "oblique" else 14.0)
                el_span = 6.0 if vkind == "front" else 10.0
                est = solve_orbit_camera_from_silhouette(
                    head_v_sub,
                    head_f_sub,
                    mask,
                    view_name=vname,
                    initial_target=head_center,
                    nominal_azimuth_deg=float(spec.get("nominal_azimuth_deg", 0.0)),
                    nominal_elevation_deg=float(spec.get("nominal_elevation_deg", 0.0)),
                    initial_distance_m=float(spec.get("initial_distance_m", 0.85)),
                    focal_mm=float(spec.get("focal_mm", 85.0)),
                    search_azimuth_span_deg=az_span,
                    search_elevation_span_deg=el_span,
                    bottom_crop_frac=0.82,
                )
            else:
                est = solve_orbit_camera_from_silhouette(
                    v_tmpl_bl,
                    diff_body.skin_triangles_np,
                    mask,
                    view_name=vname,
                    initial_target=full_center,
                    nominal_azimuth_deg=float(spec.get("nominal_azimuth_deg", 0.0)),
                    nominal_elevation_deg=float(spec.get("nominal_elevation_deg", 0.0)),
                    initial_distance_m=float(spec.get("initial_distance_m", max(2.8, full_h * 1.9))),
                    focal_mm=float(spec.get("focal_mm", 85.0)),
                    search_azimuth_span_deg=28.0,
                    search_elevation_span_deg=16.0,
                )
            cam_basis = orbit_camera_basis(
                target_bl=np.asarray(est.target_blender_m, dtype=np.float64),
                azimuth_deg=est.azimuth_deg,
                elevation_deg=est.elevation_deg,
                distance_m=est.distance_m,
                focal_mm=est.focal_mm,
                width=w,
                height=h,
            )
            cam_meta = {
                "mode": est.mode,
                "azimuth_deg": round(est.azimuth_deg, 2),
                "elevation_deg": round(est.elevation_deg, 2),
                "distance_m": round(est.distance_m, 4),
                "focal_mm": round(est.focal_mm, 2),
                "target_blender_m": [round(x, 5) for x in est.target_blender_m],
                "nominal_azimuth_deg": float(spec.get("nominal_azimuth_deg", 0.0)),
                "nominal_elevation_deg": float(spec.get("nominal_elevation_deg", 0.0)),
            }

        # Detect 638 exact GLR vit_large facial/ear landmarks on front/oblique views
        # For full-body front views, crop the upper head box from full-res RGB so GLR detects crisply!
        lm_uv = None
        lm_weights = None
        if vkind in ("front", "oblique") and region == "head":
            coords, sigmas, _ = detect_glr_landmarks(rgb, preset=config.glr_preset)
            if coords is not None:
                lm_uv = coords[glr_slots].astype(np.float32)
                sig = sigmas[glr_slots].astype(np.float32)
                lm_weights = np.clip(1.0 / np.maximum(sig, 1.5), 0.05, 0.70).astype(np.float32)
        elif vkind == "front" and region == "full":
            ys_f, xs_f = np.nonzero(mask_full)
            if len(xs_f) > 200:
                fy0, fy1 = int(ys_f.min()), int(ys_f.max())
                fx0, fx1 = int(xs_f.min()), int(xs_f.max())
                fbh = max(1, fy1 - fy0)
                fcx = 0.5 * (fx0 + fx1)
                cy0 = max(0, int(round(fy0 - 0.03 * fbh)))
                cy1 = min(rgb_full.shape[0], int(round(fy0 + 0.22 * fbh)))
                hw = int(round(0.14 * fbh))
                cx0 = max(0, int(round(fcx - hw)))
                cx1 = min(rgb_full.shape[1], int(round(fcx + hw)))
                if (cy1 - cy0) >= 64 and (cx1 - cx0) >= 64:
                    head_crop = rgb_full[cy0:cy1, cx0:cx1]
                    coords, sigmas, _ = detect_glr_landmarks(head_crop, preset=config.glr_preset)
                    if coords is not None:
                        sx_to_w = float(w) / float(rgb_full.shape[1])
                        sy_to_h = float(h) / float(rgb_full.shape[0])
                        c_full = coords[glr_slots].astype(np.float64)
                        c_full[:, 0] = (c_full[:, 0] + cx0) * sx_to_w
                        c_full[:, 1] = (c_full[:, 1] + cy0) * sy_to_h
                        lm_uv = c_full.astype(np.float32)
                        sig_raw = sigmas[glr_slots].astype(np.float32)
                        sig = sig_raw * float(sx_to_w)
                        lm_weights = np.where(
                            sig_raw > 3.5,
                            0.0,
                            np.clip(1.0 / np.maximum(sig, 0.75), 0.10, 0.70),
                        ).astype(np.float32)

        if lm_uv is not None and vkind in ("front", "oblique") and region == "head":
                # refine orbit distance & target via exact closed-form pinhole alignment on
                # interior facial landmarks so shoulder/neck framing never offsets head scale!
                if not spec.get("known_camera"):
                    with torch.no_grad():
                        uv_tmpl, _ = project_blender_pinhole_torch(
                            torch.tensor(v_tmpl_bl[body_lidx], dtype=torch.float32),
                            cam_pos=torch.tensor(cam_basis["cam_pos"], dtype=torch.float32),
                            right=torch.tensor(cam_basis["right"], dtype=torch.float32),
                            up=torch.tensor(cam_basis["up"], dtype=torch.float32),
                            fwd=torch.tensor(cam_basis["fwd"], dtype=torch.float32),
                            fx=cam_basis["fx"],
                            cx=cam_basis["cx"],
                            cy=cam_basis["cy"],
                        )
                        uv_t_np = uv_tmpl.numpy()
                        c_ref = np.median(lm_uv, axis=0)
                        c_ren = np.median(uv_t_np, axis=0)
                        r_ref = float(np.median(np.linalg.norm(lm_uv - c_ref[None, :], axis=1)))
                        r_ren = float(np.median(np.linalg.norm(uv_t_np - c_ren[None, :], axis=1)))
                        s_ratio = float(np.clip(r_ref / max(1.0, r_ren), 0.70, 1.45))
                        old_d = float(cam_meta["distance_m"])
                        new_d = old_d / s_ratio
                        fx_v = float(cam_basis["fx"])
                        cx_v, cy_v = float(cam_basis["cx"]), float(cam_basis["cy"])
                        dx_w = ((float(c_ren[0]) - cx_v) * old_d - (float(c_ref[0]) - cx_v) * new_d) / fx_v
                        dz_w = (-(float(c_ren[1]) - cy_v) * old_d + (float(c_ref[1]) - cy_v) * new_d) / fx_v
                        az_r = math.radians(float(cam_meta["azimuth_deg"]))
                        rv = np.array([math.cos(az_r), math.sin(az_r), 0.0])
                        uv_up = np.array([0.0, 0.0, 1.0])
                        new_tgt = np.asarray(cam_meta["target_blender_m"], dtype=np.float64) + rv * dx_w + uv_up * dz_w
                        cam_basis = orbit_camera_basis(
                            target_bl=new_tgt,
                            azimuth_deg=float(cam_meta["azimuth_deg"]),
                            elevation_deg=float(cam_meta["elevation_deg"]),
                            distance_m=new_d,
                            focal_mm=float(cam_meta["focal_mm"]),
                            width=w,
                            height=h,
                        )
                        cam_meta["distance_m"] = round(new_d, 4)
                        cam_meta["target_blender_m"] = [round(float(x), 5) for x in new_tgt]
                        cam_meta["mode"] = "solved_silhouette+landmarks"

        obs_list.append(
            {
                "view_name": vname,
                "view_kind": vkind,
                "region_mode": region,
                "is_known_camera": bool(spec.get("known_camera")),
                "width": w,
                "height": h,
                "bottom_crop_y": bottom_crop_y,
                "interior_mask_np": interior_mask_np,
                "normal_np": normal_np,
                "normal_t": (
                    torch.tensor(normal_np.transpose(2, 0, 1), dtype=torch.float32, device=diff_body.device)
                    if normal_np is not None
                    else None
                ),
                "depth_np": depth_np,
                "depth_is_gray": depth_is_gray,
                "depth_t": (
                    torch.tensor(depth_np[None, :, :], dtype=torch.float32, device=diff_body.device)
                    if depth_np is not None
                    else None
                ),
                "sdf_t": torch.tensor(sdf_np, dtype=torch.float32, device=diff_body.device),
                "bnd_t": torch.tensor(bnd_np, dtype=torch.float32, device=diff_body.device),
                "cam_pos_t": torch.tensor(cam_basis["cam_pos"], dtype=torch.float32, device=diff_body.device),
                "right_t": torch.tensor(cam_basis["right"], dtype=torch.float32, device=diff_body.device),
                "up_t": torch.tensor(cam_basis["up"], dtype=torch.float32, device=diff_body.device),
                "fwd_t": torch.tensor(cam_basis["fwd"], dtype=torch.float32, device=diff_body.device),
                "fx": cam_basis["fx"],
                "cx": cam_basis["cx"],
                "cy": cam_basis["cy"],
                "cam_meta": cam_meta,
                "lm_body_idx": torch.tensor(body_lidx, dtype=torch.long, device=diff_body.device) if lm_uv is not None else None,
                "lm_uv_t": torch.tensor(lm_uv, dtype=torch.float32, device=diff_body.device) if lm_uv is not None else None,
                "lm_w_t": torch.tensor(lm_weights, dtype=torch.float32, device=diff_body.device) if lm_weights is not None else None,
            }
        )
    # Harmonize initial auto-solved cameras for head turnarounds: share front distance & target Z
    # so profile views (`east`/`west`) don't start 30 mm lower or 70 mm further back before bundle adjustment!
    front_head_auto = [o for o in obs_list if not o["is_known_camera"] and o["region_mode"] == "head" and o["view_kind"] == "front"]
    if front_head_auto:
        fmeta = front_head_auto[0]["cam_meta"]
        f_dist = float(fmeta["distance_m"])
        f_tgt = np.asarray(fmeta["target_blender_m"], dtype=np.float64)
        for o in obs_list:
            if not o["is_known_camera"] and o["region_mode"] == "head":
                o["cam_meta"]["azimuth_deg"] = float(o["cam_meta"].get("nominal_azimuth_deg", o["cam_meta"]["azimuth_deg"]))
                o["cam_meta"]["elevation_deg"] = float(o["cam_meta"].get("nominal_elevation_deg", 0.0))
                if o["view_kind"] == "profile":
                    o["cam_meta"]["distance_m"] = f_dist
                    o["cam_meta"]["target_blender_m"] = [float(f_tgt[0]), float(f_tgt[1]), float(f_tgt[2])]
                cb = orbit_camera_basis(
                    target_bl=np.asarray(o["cam_meta"]["target_blender_m"], dtype=np.float64),
                    azimuth_deg=float(o["cam_meta"]["azimuth_deg"]),
                    elevation_deg=float(o["cam_meta"]["elevation_deg"]),
                    distance_m=float(o["cam_meta"]["distance_m"]),
                    focal_mm=float(o["cam_meta"]["focal_mm"]),
                    width=o["width"],
                    height=o["height"],
                )
                o["cam_pos_t"] = torch.tensor(cb["cam_pos"], dtype=torch.float32, device=diff_body.device)
                o["right_t"] = torch.tensor(cb["right"], dtype=torch.float32, device=diff_body.device)
                o["up_t"] = torch.tensor(cb["up"], dtype=torch.float32, device=diff_body.device)
                o["fwd_t"] = torch.tensor(cb["fwd"], dtype=torch.float32, device=diff_body.device)
    return obs_list


def _symmetric_pose_rotvecs(
    diff_body: DifferentiableGNMBody,
    pose_params: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Build `(64, 3)` joint axis-angle tensor from compact anatomical neutral A-pose controls.

    Restricts limb joints to anatomical neutral A-pose alignment (shoulder adduction/pitch,
    hip abduction/pitch, gentle straight-limb adjustments <= 8 deg on elbows/knees) so
    optimizer never folds elbows inward to chase torso contours.
    """
    rv = torch.zeros((diff_body.num_joints, 3), dtype=torch.float32, device=diff_body.device)
    names = diff_body.adapter.control_joint_names
    # Clamp limits (radians) per joint group — supports both straight A-pose AND raised bent-elbow scanning poses!
    limits = {
        "shoulder": 0.30,  # <= 17 deg clavicle elevation / anterior-posterior armpit alignment
        "arm": 1.85,       # <= 106 deg shoulder abduction + humerus axial roll
        "elbow": 2.05,     # <= 117 deg elbow flexion + forearm pronation/supination (supports bent-elbow poses!)
        "hand": 0.65,      # <= 37 deg wrist alignment (supports open raised palms without LBS pinch)
        "leg": 0.30,       # <= 17 deg hip stance width
        "knee": 0.08,      # <= 4.5 deg knee straightness
        "foot": 0.36,      # <= 21 deg ankle/toe-out alignment
        "toe_base": 0.35,  # <= 20 deg toe pitch/spread
        "spine_1": 0.12,
        "neck": 0.15,
        "head": 0.18,
    }
    pairs = [
        ("shoulder", "left_shoulder", "right_shoulder"),
        ("arm", "left_arm", "right_arm"),
        ("elbow", "left_elbow", "right_elbow"),
        ("hand", "left_hand", "right_hand"),
        ("leg", "left_leg", "right_leg"),
        ("knee", "left_knee", "right_knee"),
        ("foot", "left_foot", "right_foot"),
        ("toe_base", "left_toe_base", "right_toe_base"),
    ]
    for key, lname, rname in pairs:
        if key in pose_params and lname in names and rname in names:
            lim = limits[key]
            p = lim * torch.tanh(pose_params[key] / max(lim, 1e-4))
            # Mirror Y and Z rotations across the sagittal plane; keep X pitch identical.
            p_mirror = torch.stack([p[0], -p[1], -p[2]])
            rv[names.index(lname)] = p
            rv[names.index(rname)] = p_mirror
    # Compact shared anatomical hand pose (gentle thumb + 4-finger spread; never curl into a fist!)
    if "thumb" in pose_params and "left_hand_thumb_1" in names and "right_hand_thumb_1" in names:
        pt = 0.28 * torch.tanh(pose_params["thumb"] / 0.28)
        pt_m = torch.stack([pt[0], -pt[1], -pt[2]])
        for suffix, gain in (("1", 1.0), ("2", 0.55)):
            ln, rn = f"left_hand_thumb_{suffix}", f"right_hand_thumb_{suffix}"
            if ln in names and rn in names:
                rv[names.index(ln)] = pt * gain
                rv[names.index(rn)] = pt_m * gain
    if "fingers" in pose_params:
        pf = 0.22 * torch.tanh(pose_params["fingers"] / 0.22)
        pf_m = torch.stack([pf[0], -pf[1], -pf[2]])
        for fname in ("index", "middle", "ring", "pinky"):
            for suffix, gain in (("1", 1.0), ("2", 0.60)):
                ln, rn = f"left_hand_{fname}_{suffix}", f"right_hand_{fname}_{suffix}"
                if ln in names and rn in names:
                    rv[names.index(ln)] = pf * gain
                    rv[names.index(rn)] = pf_m * gain
    for single in ("spine_1", "neck", "head"):
        if single in pose_params and single in names:
            lim = limits[single]
            rv[names.index(single)] = lim * torch.tanh(pose_params[single] / max(lim, 1e-4))
    return rv


def _view_bidirectional_silhouette_loss(
    verts_bl: torch.Tensor,
    obs: dict[str, Any],
    sil_vidx: np.ndarray,
) -> tuple[torch.Tensor, float]:
    """Bidirectional Chamfer silhouette loss (mesh contour -> ref SDF + ref boundary -> nearest mesh contour)."""
    if len(sil_vidx) < 16 or len(obs["bnd_t"]) < 16:
        z = torch.tensor(0.0, dtype=torch.float32, device=verts_bl.device)
        return z, 0.0
    sil_t = torch.tensor(sil_vidx, dtype=torch.long, device=verts_bl.device)
    uv_all, _ = project_blender_pinhole_torch(
        verts_bl[sil_t],
        cam_pos=obs["cam_pos_t"],
        right=obs["right_t"],
        up=obs["up_t"],
        fwd=obs["fwd_t"],
        fx=obs["fx"],
        cx=obs["cx"],
        cy=obs["cy"],
    )
    # In head mode, filter silhouette vertices strictly above the neck bottom-crop line.
    if obs["region_mode"] == "head":
        keep = (uv_all[:, 1] >= 2.0) & (uv_all[:, 1] < float(obs["bottom_crop_y"] - 3))
        if int(keep.sum()) < 16:
            z = torch.tensor(0.0, dtype=torch.float32, device=verts_bl.device)
            return z, 0.0
        uv_sil = uv_all[keep]
    else:
        uv_sil = uv_all

    # 1. Forward term (mesh silhouette -> reference silhouette via exact SDF):
    # Only penalize outer-envelope silhouette vertices (exclude interior self-occluding contours that lie deep inside mask!).
    sdf_vals = _sample_sdf_bilinear(obs["sdf_t"], uv_sil, obs["width"], obs["height"])
    # Points outside the mask (sdf > 0) MUST be pulled inward; points slightly inside (-10..0) pull toward boundary.
    outer_mask = sdf_vals > -10.0
    if int(outer_mask.sum()) >= 8:
        fwd_err = F.smooth_l1_loss(sdf_vals[outer_mask], torch.zeros_like(sdf_vals[outer_mask]), beta=2.5)
    else:
        fwd_err = F.smooth_l1_loss(sdf_vals, torch.zeros_like(sdf_vals), beta=2.5)

    # 2. Reverse term (every reference silhouette boundary pixel -> nearest projected mesh silhouette vertex):
    # Pulls missing/sunken ears, chin, nose, chest, glutes, hands, feet OUTWARD onto the true contour!
    with torch.no_grad():
        dmat = torch.cdist(obs["bnd_t"], uv_sil)  # (M, K)
        nn_idx = torch.argmin(dmat, dim=1)
        nn_dist = torch.min(dmat, dim=1).values
        # Trim extreme outlier correspondences (> 18% of image height) during early convergence
        valid_rev = nn_dist < (obs["height"] * 0.18)
    if int(valid_rev.sum()) >= 12:
        diff_rev = uv_sil[nn_idx[valid_rev]] - obs["bnd_t"][valid_rev]
        rev_err = F.smooth_l1_loss(diff_rev, torch.zeros_like(diff_rev), beta=2.5)
        med_px = float(torch.median(nn_dist[valid_rev]).item())
    else:
        rev_err = torch.tensor(0.0, dtype=torch.float32, device=verts_bl.device)
        med_px = 99.0

    # Normalize by image height so full-body and head views balance cleanly
    norm = float(obs["height"]) / 384.0
    return (fwd_err + 1.15 * rev_err) / (norm * norm), med_px


def _view_landmark_loss(
    verts_bl: torch.Tensor,
    obs: dict[str, Any],
) -> tuple[torch.Tensor, float]:
    """Exact 638-landmark `GLR vit_large` 2D reprojection loss (including 30 ear landmarks)."""
    if obs["lm_uv_t"] is None:
        return torch.tensor(0.0, dtype=torch.float32, device=verts_bl.device), 0.0
    uv_pred, _ = project_blender_pinhole_torch(
        verts_bl[obs["lm_body_idx"]],
        cam_pos=obs["cam_pos_t"],
        right=obs["right_t"],
        up=obs["up_t"],
        fwd=obs["fwd_t"],
        fx=obs["fx"],
        cx=obs["cx"],
        cy=obs["cy"],
    )
    diff = uv_pred - obs["lm_uv_t"]
    # Smooth L1 (Huber) prevents a single occluded oblique landmark from tearing the mesh.
    per_pt = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=3.0, reduction="none").sum(dim=-1)
    loss = (per_pt * obs["lm_w_t"]).sum() / torch.clamp(obs["lm_w_t"].sum(), min=1e-4)
    med_px = float(torch.median(torch.linalg.norm(diff, dim=-1)).item())
    return loss, med_px


def fit_whole_body_and_head_sculpt(
    subject_id: str,
    view_specs: list[dict[str, Any]],
    *,
    config: SculptConfig | None = None,
    allow_frozen_holdout: bool = False,
    out_dir: Path | None = None,
) -> SculptResult:
    """Fit a pure-clay full-body + head + ear + hand + foot GNM sculpt from multi-view images."""
    assert_not_holdout(subject_id, allow_frozen_holdout=allow_frozen_holdout)
    cfg = config if config is not None else SculptConfig()

    diff_body = DifferentiableGNMBody()
    obs_list = _prepare_view_observations(diff_body, view_specs, config=cfg)

    has_full_views = any(o["region_mode"] == "full" for o in obs_list)
    has_head_views = any(o["region_mode"] == "head" for o in obs_list)

    # =========================================================================
    # LAYER 1 (Stage A): Parametric Whole-Body + Head + Straight-Limb A-Pose Alignment
    # =========================================================================
    beta = torch.zeros(diff_body.adapter.identity_dim, dtype=torch.float32, requires_grad=True)
    root_trans = torch.zeros(3, dtype=torch.float32, requires_grad=True)
    pose_params: dict[str, torch.Tensor] = {}
    if cfg.fit_pose_alignment and has_full_views:
        for k in ("shoulder", "arm", "elbow", "hand", "thumb", "fingers", "leg", "knee", "foot", "toe_base", "spine_1", "neck", "head"):
            pose_params[k] = torch.zeros(3, dtype=torch.float32, requires_grad=True)

        # Coarse sweep over symmetric shoulder adduction (`arm_z`), hip stance (`leg_z`),
        # and humerus axial roll (`arm_x`) so forearms and palms start aligned cleanly with front.png!
        front_full = [o for o in obs_list if o["region_mode"] == "full" and o["view_kind"] == "front"]
        if front_full:
            fobs = front_full[0]
            best_score = 1e9
            best_arm_z = 0.0
            best_leg_z = 0.0
            with torch.no_grad():
                v0_rest, j0_rest = diff_body.evaluate_neutral(beta)
                # Coarse sweep supporting BOTH straight A-pose AND raised/bent-elbow poses!
                best_elbow_vec = torch.zeros(3, dtype=torch.float32)
                best_arm_vec = torch.zeros(3, dtype=torch.float32)
                arm_candidates = [
                    # Straight A-pose candidates
                    ([0.0, 0.0, math.radians(ad)], [0.0, 0.0, 0.0])
                    for ad in (-28.0, -18.0, -8.0, 0.0, 12.0, 24.0)
                ] + [
                    # Raised bent-elbow W-pose / goalpost candidates (including forearm supination `ex` for open forward palms!)
                    ([math.radians(rx), 0.0, math.radians(az)], [math.radians(ex), math.radians(ey), math.radians(ez)])
                    for az in (-30.0, -12.0, 5.0)
                    for rx in (-35.0, 0.0, 35.0)
                    for ex in (-75.0, 0.0, 85.0)
                    for ey, ez in ((0.0, 85.0), (0.0, 105.0), (0.0, -85.0))
                ]
                for arm_r, elb_r in arm_candidates:
                    test_p = {
                        "arm": torch.tensor(arm_r, dtype=torch.float32),
                        "elbow": torch.tensor(elb_r, dtype=torch.float32),
                        "leg": torch.tensor([0.0, 0.0, -0.05], dtype=torch.float32),
                    }
                    rv_t = _symmetric_pose_rotvecs(diff_body, test_p)
                    vp_bl = gnm_yup_to_blender_zup_torch(diff_body.pose_lbs(v0_rest, j0_rest, rv_t))
                    sv = _extract_occluding_silhouette_vertices(
                        vp_bl.cpu().numpy(),
                        diff_body.skin_triangles_np,
                        diff_body.skin_int_edges,
                        diff_body.skin_adj_faces,
                        fobs["cam_pos_t"].cpu().numpy(),
                    )
                    ls, _ = _view_bidirectional_silhouette_loss(vp_bl, fobs, sv)
                    val = float(ls.item())
                    if val < best_score:
                        best_score = val
                        best_arm_vec = torch.tensor(arm_r, dtype=torch.float32)
                        best_elbow_vec = torch.tensor(elb_r, dtype=torch.float32)

                # Refine leg stance and humerus axial roll around best coarse arm/elbow pose
                for leg_deg in (-10.0, -5.0, 0.0, 5.0):
                    test_p = {
                        "arm": best_arm_vec,
                        "elbow": best_elbow_vec,
                        "leg": torch.tensor([0.0, 0.0, math.radians(leg_deg)], dtype=torch.float32),
                    }
                    rv_t = _symmetric_pose_rotvecs(diff_body, test_p)
                    vp_bl = gnm_yup_to_blender_zup_torch(diff_body.pose_lbs(v0_rest, j0_rest, rv_t))
                    sv = _extract_occluding_silhouette_vertices(
                        vp_bl.cpu().numpy(),
                        diff_body.skin_triangles_np,
                        diff_body.skin_int_edges,
                        diff_body.skin_adj_faces,
                        fobs["cam_pos_t"].cpu().numpy(),
                    )
                    ls, _ = _view_bidirectional_silhouette_loss(vp_bl, fobs, sv)
                    val = float(ls.item())
                    if val < best_score:
                        best_score = val
                        best_leg_z = math.radians(leg_deg)

                best_roll_score = best_score
                best_arm_x = float(best_arm_vec[0].item())
                for roll_deg in (-75.0, -45.0, -20.0, 0.0, 20.0, 45.0, 75.0):
                    cand_arm = best_arm_vec.clone()
                    cand_arm[0] = math.radians(roll_deg)
                    test_p = {
                        "arm": cand_arm,
                        "elbow": best_elbow_vec,
                        "leg": torch.tensor([0.0, 0.0, best_leg_z], dtype=torch.float32),
                    }
                    rv_t = _symmetric_pose_rotvecs(diff_body, test_p)
                    vp_bl = gnm_yup_to_blender_zup_torch(diff_body.pose_lbs(v0_rest, j0_rest, rv_t))
                    sv = _extract_occluding_silhouette_vertices(
                        vp_bl.cpu().numpy(),
                        diff_body.skin_triangles_np,
                        diff_body.skin_int_edges,
                        diff_body.skin_adj_faces,
                        fobs["cam_pos_t"].cpu().numpy(),
                    )
                    ls, _ = _view_bidirectional_silhouette_loss(vp_bl, fobs, sv)
                    val = float(ls.item())
                    if val < best_roll_score:
                        best_roll_score = val
                        best_arm_x = math.radians(roll_deg)
                best_arm_vec[0] = best_arm_x
                pose_params["arm"].data.copy_(best_arm_vec)
                pose_params["elbow"].data.copy_(best_elbow_vec)
                pose_params["leg"].data[2] = best_leg_z

    # Mask which identity dimensions are active AND enforce anatomical symmetry/bounds:
    # - Never let individual finger phalanx `skel_*_hand_*` multipliers invert fingers into the palm!
    # - Keep `face_` in clean leading anatomical modes (0..49) with progressive PCA regularization so
    #   noisy tail modes never pinch lips/nostrils into grimaces!
    active_beta_mask = torch.zeros(diff_body.adapter.identity_dim, dtype=torch.float32)
    beta_bound = torch.full((diff_body.adapter.identity_dim,), 2.5, dtype=torch.float32)
    beta_prior_w = torch.ones(diff_body.adapter.identity_dim, dtype=torch.float32)

    # Mirror symmetric left/right skeletal bone-length pairs so left & right limbs stay equal!
    skel_mirror_pairs: list[tuple[int, int]] = []
    id_name_to_idx = {n: i for i, n in enumerate(diff_body.adapter.identity_names)}
    finger_tokens = ("thumb", "index", "middle", "ring", "pinky")

    for i, name in enumerate(diff_body.adapter.identity_names):
        if name.startswith("face_"):
            mode_k = int(name.split("_")[1])
            if mode_k < 50:
                active_beta_mask[i] = 1.0
                beta_bound[i] = 2.6
                beta_prior_w[i] = 1.0 + 0.12 * mode_k
        elif name.startswith("eyes_"):
            active_beta_mask[i] = 1.0
            beta_bound[i] = 1.5
            beta_prior_w[i] = 2.0
        elif has_full_views and name.startswith("body_"):
            mode_k = int(name.split("_")[1])
            if mode_k < 60:
                active_beta_mask[i] = 1.0
                beta_bound[i] = 2.5
                beta_prior_w[i] = 1.0 + 0.08 * mode_k
        elif has_full_views and name.startswith("hand_"):
            active_beta_mask[i] = 1.0
            beta_bound[i] = 1.2
            beta_prior_w[i] = 3.0
        elif has_full_views and name.startswith("skel_"):
            if any(ft in name for ft in finger_tokens):
                continue  # NEVER telescope individual finger phalanges from a full-body silhouette!
            active_beta_mask[i] = 1.0
            beta_bound[i] = 0.22  # anatomical +-22% bone-length bound
            beta_prior_w[i] = 8.0
            if "_left_" in name:
                rname = name.replace("_left_", "_right_")
                if rname in id_name_to_idx:
                    skel_mirror_pairs.append((i, id_name_to_idx[rname]))

    # Separate learning rates matching GNM basis RMS (skel is ~50x larger per unit than face/body!)
    beta_skel = torch.zeros(diff_body.adapter.identity_dim, dtype=torch.float32, requires_grad=True)
    beta_shape = torch.zeros(diff_body.adapter.identity_dim, dtype=torch.float32, requires_grad=True)
    skel_mask = torch.tensor(
        [1.0 if (active_beta_mask[i] > 0.5 and diff_body.adapter.identity_names[i].startswith("skel_")) else 0.0 for i in range(diff_body.adapter.identity_dim)],
        dtype=torch.float32,
    )
    shape_mask = active_beta_mask - skel_mask

    def _effective_beta() -> torch.Tensor:
        b = beta_skel * skel_mask + beta_shape * shape_mask
        # Smooth anatomical clamping via tanh
        b = beta_bound * torch.tanh(b / torch.clamp(beta_bound, min=1e-4))
        # Enforce exact left/right skeletal symmetry
        if skel_mirror_pairs:
            b_list = b.clone()
            for li, ri in skel_mirror_pairs:
                avg = 0.5 * (b[li] + b[ri])
                b_list[li] = avg
                b_list[ri] = avg
            b = b_list
        return b

    # Differentiable per-view camera bundle adjustment for pluggable (non-known) cameras!
    # Optimizes `(az, el, dist, target)` jointly with `beta` in Stage A so multi-view AI
    # turnarounds lock into one coherent 3D camera rig BEFORE Stage B freeform sculpting.
    cam_opt_params: dict[str, dict[str, torch.Tensor]] = {}
    cam_param_list: list[torch.Tensor] = []
    for obs in obs_list:
        if not obs["is_known_camera"]:
            cm = obs["cam_meta"]
            p_az = torch.tensor(math.radians(float(cm["azimuth_deg"])), dtype=torch.float32, requires_grad=True)
            p_el = torch.tensor(math.radians(float(cm["elevation_deg"])), dtype=torch.float32, requires_grad=True)
            p_ld = torch.tensor(math.log(max(0.25, float(cm["distance_m"]))), dtype=torch.float32, requires_grad=True)
            p_tg = torch.tensor(cm["target_blender_m"], dtype=torch.float32, requires_grad=True)
            cam_opt_params[obs["view_name"]] = {
                "az": p_az, "el": p_el, "log_dist": p_ld, "tgt": p_tg,
                "az0": float(math.radians(float(cm["azimuth_deg"]))),
                "el0": float(math.radians(float(cm["elevation_deg"]))),
                "ld0": float(math.log(max(0.25, float(cm["distance_m"])))),
                "tgt0": torch.tensor(cm["target_blender_m"], dtype=torch.float32),
            }
            cam_param_list.extend([p_az, p_el, p_ld, p_tg])

    opt_a = torch.optim.Adam(
        [
            {"params": [beta_shape], "lr": 0.05},
            {"params": [beta_skel], "lr": 0.008},
            {"params": [root_trans], "lr": 0.006},
            {"params": list(pose_params.values()), "lr": 0.02},
            {"params": cam_param_list, "lr": 0.008},
        ]
    )

    cached_sil: dict[str, np.ndarray] = {}
    cached_vis_a: dict[str, np.ndarray] = {}
    cached_depth_aff_a: dict[str, tuple[float, float, float]] = {}
    normal_signs_verified = False
    has_normal_depth = any(o["normal_t"] is not None or o["depth_t"] is not None for o in obs_list)
    tris_t_all = torch.tensor(diff_body.skin_triangles_np, dtype=torch.long, device=diff_body.device)
    stage_a_log: dict[str, float] = {}

    def _refresh_visibility_and_depth(
        v_np: np.ndarray,
        views: list[dict[str, Any]],
        vis_store: dict[str, np.ndarray],
        aff_store: dict[str, tuple[float, float, float]],
        *,
        verify_signs: bool = False,
    ) -> None:
        head_cut_z = float(v_np[diff_body.skin_mask_np, 2].max()) - 0.28
        for obs in views:
            if obs["normal_t"] is None and obs["depth_t"] is None:
                continue
            vn = obs["view_name"]
            cpos = obs["cam_pos_t"].detach().cpu().numpy()
            rv = obs["right_t"].detach().cpu().numpy()
            uv_ax = obs["up_t"].detach().cpu().numpy()
            fv = obs["fwd_t"].detach().cpu().numpy()
            vis = compute_visible_skin_vertices(
                v_np,
                diff_body.skin_triangles_np,
                diff_body.skin_mask_np,
                cam_pos=cpos,
                right=rv,
                up=uv_ax,
                fwd=fv,
                fx=obs["fx"],
                cx=obs["cx"],
                cy=obs["cy"],
                width=obs["width"],
                height=obs["height"],
                interior_mask_np=obs["interior_mask_np"],
                bottom_cut_z=head_cut_z if obs["region_mode"] == "head" else None,
            )
            vis_store[vn] = vis
            if verify_signs and obs["normal_np"] is not None and len(vis) >= 40:
                fixed_n, signs, score = verify_normal_map_sign(
                    obs["normal_np"],
                    v_np,
                    diff_body.skin_triangles_np,
                    vis,
                    cam_pos=cpos,
                    right=rv,
                    up=uv_ax,
                    fwd=fv,
                    fx=obs["fx"],
                    cx=obs["cx"],
                    cy=obs["cy"],
                )
                obs["normal_np"] = fixed_n
                obs["normal_t"] = torch.tensor(fixed_n.transpose(2, 0, 1), dtype=torch.float32, device=diff_body.device)
                obs["normal_sign"] = [float(signs[0]), float(signs[1]), round(score, 3)]
            if obs["depth_np"] is not None and len(vis) >= 80:
                rel = v_np[vis] - cpos[None, :]
                zc = np.maximum(rel @ fv, 1e-4)
                u_px = np.clip(np.rint(obs["fx"] * ((rel @ rv) / zc) + obs["cx"]).astype(np.int32), 0, obs["width"] - 1)
                v_px = np.clip(np.rint(-obs["fx"] * ((rel @ uv_ax) / zc) + obs["cy"]).astype(np.int32), 0, obs["height"] - 1)
                d_samples = obs["depth_np"][v_px, u_px]
                aff_store[vn] = calibrate_depth_irls(
                    d_samples,
                    -zc,
                    allow_negative_slope=bool(obs["depth_is_gray"]),
                )

    for step in range(cfg.stage_a_steps):
        opt_a.zero_grad()
        eff_beta = _effective_beta()
        v_rest, j_rest = diff_body.evaluate_neutral(eff_beta)
        rv_pose = _symmetric_pose_rotvecs(diff_body, pose_params) if pose_params else torch.zeros((diff_body.num_joints, 3))
        v_posed_yup = diff_body.pose_lbs(v_rest, j_rest, rv_pose, root_translation=root_trans)
        v_posed_bl = gnm_yup_to_blender_zup_torch(v_posed_yup)

        # Update differentiable camera tensors for any bundle-adjusted view
        loss_cam_prior = torch.tensor(0.0)
        for obs in obs_list:
            vn = obs["view_name"]
            if vn in cam_opt_params:
                cp = cam_opt_params[vn]
                # Clamp elevation within +-6 deg and azimuth tightly around calibrated turntable angles
                az_span = math.radians(
                    4.0 if obs["view_kind"] in ("front", "profile", "back") else 7.0
                )
                el_span = math.radians(6.0)
                az_eff = cp["az0"] + az_span * torch.tanh((cp["az"] - cp["az0"]) / az_span)
                el_eff = cp["el0"] + el_span * torch.tanh((cp["el"] - cp["el0"]) / el_span)
                dist_eff = torch.exp(cp["log_dist"])
                cpos, r_v, u_v, f_v, fx_v, cx_v, cy_v = orbit_camera_basis_torch(
                    cp["tgt"], az_eff, el_eff, dist_eff,
                    focal_mm=float(obs["cam_meta"]["focal_mm"]),
                    width=obs["width"], height=obs["height"],
                )
                obs["cam_pos_t"] = cpos
                obs["right_t"] = r_v
                obs["up_t"] = u_v
                obs["fwd_t"] = f_v
                # Soft prior keeping elevation near nominal & distance/target coherent across views
                loss_cam_prior = loss_cam_prior + 2.0 * (el_eff - cp["el0"]) ** 2 + 0.5 * (cp["log_dist"] - cp["ld0"]) ** 2 + 8.0 * ((cp["tgt"] - cp["tgt0"]) ** 2).sum()

        if step % 12 == 0:
            v_np = v_posed_bl.detach().cpu().numpy()
            head_cut_z = float(v_np[diff_body.skin_mask_np, 2].max()) - 0.29
            for obs in obs_list:
                cached_sil[obs["view_name"]] = _extract_occluding_silhouette_vertices(
                    v_np,
                    diff_body.skin_triangles_np,
                    diff_body.skin_int_edges,
                    diff_body.skin_adj_faces,
                    obs["cam_pos_t"].detach().cpu().numpy(),
                    bottom_cut_z=head_cut_z if obs["region_mode"] == "head" else None,
                )
        # After cameras & landmarks settle (step >= 36), turn on dense Normal + Depth supervision for Stage A!
        if has_normal_depth and step >= 36 and step % 24 == 12:
            v_np = v_posed_bl.detach().cpu().numpy()
            _refresh_visibility_and_depth(
                v_np, obs_list, cached_vis_a, cached_depth_aff_a, verify_signs=(not normal_signs_verified)
            )
            normal_signs_verified = True

        loss_sil_total = torch.tensor(0.0)
        loss_lm_total = torch.tensor(0.0)
        loss_nd_total = torch.tensor(0.0)
        vn_bl_a = compute_skin_vertex_normals_torch(v_posed_bl, tris_t_all) if (has_normal_depth and cached_vis_a) else None

        for obs in obs_list:
            ls, med_px = _view_bidirectional_silhouette_loss(v_posed_bl, obs, cached_sil[obs["view_name"]])
            w_view = 1.8 if obs["view_kind"] == "front" else 1.0
            if obs["region_mode"] == "head":
                w_view *= 1.5
            loss_sil_total = loss_sil_total + w_view * ls
            stage_a_log[f"{obs['view_name']}_sil_med_px"] = round(med_px, 2)

            if obs["lm_uv_t"] is not None:
                llm, lm_med = _view_landmark_loss(v_posed_bl, obs)
                loss_lm_total = loss_lm_total + (2.5 if obs["view_kind"] == "front" else 1.8) * llm
                stage_a_log[f"{obs['view_name']}_lm_med_px"] = round(lm_med, 2)

            if vn_bl_a is not None and obs["view_name"] in cached_vis_a:
                ln, ld, n_deg, d_mm = view_normal_and_depth_loss(
                    v_posed_bl,
                    vn_bl_a,
                    obs,
                    cached_vis_a[obs["view_name"]],
                    depth_affine=cached_depth_aff_a.get(obs["view_name"]),
                )
                w_nd = 1.5 if obs["view_kind"] == "front" else 0.9
                loss_nd_total = loss_nd_total + w_nd * (cfg.normal_weight * 0.65 * ln + cfg.depth_weight * 0.65 * ld)
                if n_deg > 0:
                    stage_a_log[f"{obs['view_name']}_norm_med_deg"] = round(n_deg, 2)
                if d_mm > 0:
                    stage_a_log[f"{obs['view_name']}_depth_med_mm"] = round(d_mm, 2)

        # Progressive mode-weighted PCA prior (keeps shapes clean and anatomical)
        loss_prior = cfg.pca_prior_weight * (beta_prior_w * (eff_beta * eff_beta)).mean()
        if pose_params:
            loss_pose = 0.25 * sum((p * p).sum() for k, p in pose_params.items() if k in ("knee", "spine_1", "neck"))
            loss_pose = loss_pose + 0.35 * sum((p * p).sum() for k, p in pose_params.items() if k in ("thumb", "fingers"))
            loss_pose = loss_pose + 0.015 * sum((p * p).sum() for k, p in pose_params.items() if k not in ("knee", "spine_1", "neck", "thumb", "fingers"))
        else:
            loss_pose = torch.tensor(0.0)

        loss = loss_sil_total + loss_lm_total + loss_nd_total + loss_prior + loss_pose + loss_cam_prior
        loss.backward()
        opt_a.step()

    # Freeze Layer 1 parametric neutral mesh, joint alignment, AND bundle-adjusted cameras!
    with torch.no_grad():
        eff_beta_final = _effective_beta().detach()
        v_param_yup, j_param_yup = diff_body.evaluate_neutral(eff_beta_final)
        rv_pose_fixed = (
            _symmetric_pose_rotvecs(diff_body, {k: v.detach() for k, v in pose_params.items()})
            if pose_params
            else torch.zeros((diff_body.num_joints, 3))
        )
        root_trans_fixed = root_trans.detach()
        for obs in obs_list:
            vn = obs["view_name"]
            if vn in cam_opt_params:
                cp = cam_opt_params[vn]
                az_span = math.radians(
                    4.0 if obs["view_kind"] in ("front", "profile", "back") else 7.0
                )
                el_span = math.radians(6.0)
                az_eff = cp["az0"] + az_span * torch.tanh((cp["az"] - cp["az0"]) / az_span)
                el_eff = cp["el0"] + el_span * torch.tanh((cp["el"] - cp["el0"]) / el_span)
                dist_eff = torch.exp(cp["log_dist"])
                cpos, r_v, u_v, f_v, _, _, _ = orbit_camera_basis_torch(
                    cp["tgt"], az_eff, el_eff, dist_eff,
                    focal_mm=float(obs["cam_meta"]["focal_mm"]),
                    width=obs["width"], height=obs["height"],
                )
                obs["cam_pos_t"] = cpos.detach()
                obs["right_t"] = r_v.detach()
                obs["up_t"] = u_v.detach()
                obs["fwd_t"] = f_v.detach()
                obs["cam_meta"]["azimuth_deg"] = round(math.degrees(float(az_eff.item())), 2)
                obs["cam_meta"]["elevation_deg"] = round(math.degrees(float(el_eff.item())), 2)
                obs["cam_meta"]["distance_m"] = round(float(dist_eff.item()), 4)
                obs["cam_meta"]["target_blender_m"] = [round(float(x), 5) for x in cp["tgt"].detach().cpu().numpy()]
                obs["cam_meta"]["mode"] = "bundle_adjusted"

    # =========================================================================
    # LAYER 2 (Stage B): Smooth Band-Limited Ray-Locked Clay Sculpt
    # =========================================================================
    # Regularizing the latent brush inputs `u_coarse` / `u_mid` directly prevents
    # Adam from deconvolving the Laplacian filter, while dihedral-normal preservation
    # and excluding fine fingers/toes/mouth-sock/eye-sockets from coarse silhouette
    # pulling guarantees 0 inverted triangles and smooth anatomical clay!
    with torch.no_grad():
        lap_ref = torch.sparse.mm(diff_body.laplacian, v_param_yup)  # (N, 3)
        e_idx = diff_body.skin_edges
        edge_len_ref = torch.linalg.norm(v_param_yup[e_idx[:, 0]] - v_param_yup[e_idx[:, 1]], dim=-1)

        # Reference face normals for dihedral/orientation preservation (prevents ANY triangle flip!)
        tris_t = torch.tensor(diff_body.skin_triangles_np, dtype=torch.long, device=diff_body.device)
        def _unit_face_normals(verts: torch.Tensor) -> torch.Tensor:
            fn = torch.cross(verts[tris_t[:, 1]] - verts[tris_t[:, 0]], verts[tris_t[:, 2]] - verts[tris_t[:, 0]], dim=-1)
            return fn / torch.clamp(torch.linalg.norm(fn, dim=-1, keepdim=True), min=1e-8)

        fn_ref = _unit_face_normals(v_param_yup)

        vg = diff_body.adapter.vertex_groups
        skin_float = diff_body.skin_mask.float().unsqueeze(-1)
        # Protect delicate interior & fine-digit geometry from coarse 2D silhouette pinching:
        # mouth_sock, eye_sockets, eyelid margins, hands (fingers), and feet (toes) stay clean & anatomical!
        protected_inner = (
            (vg.get("mouth_sock", np.zeros(diff_body.num_verts)) > 0.5)
            | (vg.get("eye_sockets", np.zeros(diff_body.num_verts)) > 0.5)
        )
        hands_np = (vg["left_hand"] > 0.5) | (vg["right_hand"] > 0.5)
        y_np = v_param_yup[:, 1].cpu().numpy()
        ymin_np = float(y_np[diff_body.skin_mask_np].min())
        toes_np = diff_body.skin_mask_np & (y_np < ymin_np + 0.065)

        sculpt_w_np = diff_body.skin_mask_np.astype(np.float32)
        sculpt_w_np[protected_inner] = 0.0
        sculpt_w_np[hands_np] = 0.0
        sculpt_w_np[toes_np] = 0.15
        if not has_full_views:
            head_neck_np = y_np >= (float(y_np[diff_body.skin_mask_np].max()) - 0.31)
            sculpt_w_np *= head_neck_np.astype(np.float32)

        # Smooth mask transitions over 8 rings so wrist/ankle/lip boundaries blend seamlessly
        sculpt_mask = torch.tensor(sculpt_w_np, dtype=torch.float32, device=diff_body.device).unsqueeze(-1)
        sculpt_mask = diff_body.diffuse(sculpt_mask, steps=8) * skin_float
        sculpt_mask[torch.tensor(protected_inner, dtype=torch.bool, device=diff_body.device)] = 0.0
        sculpt_mask[torch.tensor(hands_np, dtype=torch.bool, device=diff_body.device)] = 0.0

        mid_mask = sculpt_mask.clone()
        fine_mask = sculpt_mask.clone()
        if not has_normal_depth:
            mid_mask[diff_body.ears_mask] = mid_mask[diff_body.ears_mask] * 0.25
        mid_mask[diff_body.feet_mask] = mid_mask[diff_body.feet_mask] * 0.20
        fine_mask[diff_body.feet_mask] = fine_mask[diff_body.feet_mask] * 0.15
        # Keep fine brush focused on head/face/ears (or skin with dense normal supervision)
        if not has_full_views:
            fine_mask = fine_mask * diff_body.head_mask.float().unsqueeze(-1)

        detail_w = torch.ones(diff_body.num_verts, dtype=torch.float32, device=diff_body.device)
        # When dense normal+depth maps supervise face & ears, allow crisp anatomical relief instead of over-damping!
        detail_w[diff_body.ears_mask] = 2.2 if has_normal_depth else 6.0
        detail_w[diff_body.head_mask] = 1.6 if has_normal_depth else 4.0

    u_coarse = torch.zeros_like(v_param_yup, requires_grad=True)
    u_mid = torch.zeros_like(v_param_yup, requires_grad=True)
    u_fine = torch.zeros_like(v_param_yup, requires_grad=True)
    use_fine = bool(has_normal_depth and cfg.enable_fine_brush)

    def _current_delta_v() -> torch.Tensor:
        if use_fine:
            # 3-scale anatomical clay brush: macro (22-ring), mid features (7-ring), fine creases/alae/ears (3-ring)
            d_c = diff_body.diffuse(u_coarse * sculpt_mask, steps=22) * sculpt_mask
            d_m = diff_body.diffuse(u_mid * mid_mask, steps=7) * mid_mask
            d_f = diff_body.diffuse(u_fine * fine_mask, steps=3) * fine_mask
            return d_c + d_m + d_f
        # Band-limited multi-scale clay brush: broad 28-ring macro shape + 12-ring anatomical features
        d_c = diff_body.diffuse(u_coarse * sculpt_mask, steps=28) * sculpt_mask
        d_m = diff_body.diffuse(u_mid * mid_mask, steps=12) * mid_mask
        return d_c + d_m

    front_obs = [o for o in obs_list if o["view_kind"] == "front" or o["view_name"] in ("front", "head_front")]
    profile_obs = [o for o in obs_list if o["view_kind"] == "profile" or "90" in o["view_name"] or o["view_name"] in ("east", "west")]
    oblique_rear_obs = [o for o in obs_list if o not in front_obs and o not in profile_obs]

    locked_rays: list[dict[str, Any]] = []
    stage_b_log: dict[str, Any] = {}
    stage_verts_yup: dict[str, np.ndarray] = {
        "template": diff_body.adapter.template_vertices.copy(),
        "stage_a": v_param_yup.detach().cpu().numpy().astype(np.float64),
    }

    def _run_ray_lock_phase(
        phase_name: str,
        active_obs: list[dict[str, Any]],
        n_steps: int,
        lr: float,
    ) -> None:
        nonlocal normal_signs_verified
        if not active_obs or n_steps <= 0:
            return
        param_groups = [
            {"params": [u_coarse], "lr": lr * 1.8},
            {"params": [u_mid], "lr": lr * 0.9},
        ]
        if use_fine:
            param_groups.append({"params": [u_fine], "lr": lr * 0.55})
        opt = torch.optim.Adam(param_groups)
        phase_sil: dict[str, np.ndarray] = {}
        phase_vis: dict[str, np.ndarray] = {}
        phase_aff: dict[str, tuple[float, float, float]] = {}
        phase_metrics: dict[str, float] = {}

        for st in range(n_steps):
            opt.zero_grad()
            dv = _current_delta_v()
            v_curr_yup = v_param_yup + dv
            v_posed_yup = diff_body.pose_lbs(v_curr_yup, j_param_yup, rv_pose_fixed, root_translation=root_trans_fixed)
            v_posed_bl = gnm_yup_to_blender_zup_torch(v_posed_yup)

            if st % 10 == 0:
                v_np = v_posed_bl.detach().cpu().numpy()
                head_cut_z = float(v_np[diff_body.skin_mask_np, 2].max()) - 0.29
                for obs in active_obs:
                    phase_sil[obs["view_name"]] = _extract_occluding_silhouette_vertices(
                        v_np,
                        diff_body.skin_triangles_np,
                        diff_body.skin_int_edges,
                        diff_body.skin_adj_faces,
                        obs["cam_pos_t"].cpu().numpy(),
                        bottom_cut_z=head_cut_z if obs["region_mode"] == "head" else None,
                    )
            if has_normal_depth and st % 20 == 0:
                v_np = v_posed_bl.detach().cpu().numpy()
                _refresh_visibility_and_depth(
                    v_np, active_obs, phase_vis, phase_aff, verify_signs=(not normal_signs_verified)
                )
                normal_signs_verified = True

            loss_sil = torch.tensor(0.0)
            loss_lm = torch.tensor(0.0)
            loss_nd = torch.tensor(0.0)
            vn_bl = compute_skin_vertex_normals_torch(v_posed_bl, tris_t_all) if has_normal_depth else None

            for obs in active_obs:
                ls, med_px = _view_bidirectional_silhouette_loss(v_posed_bl, obs, phase_sil[obs["view_name"]])
                loss_sil = loss_sil + ls
                phase_metrics[f"{obs['view_name']}_sil_med_px"] = round(med_px, 2)
                if obs["lm_uv_t"] is not None:
                    llm, lm_med = _view_landmark_loss(v_posed_bl, obs)
                    loss_lm = loss_lm + 1.2 * llm
                    phase_metrics[f"{obs['view_name']}_lm_med_px"] = round(lm_med, 2)
                if vn_bl is not None and obs["view_name"] in phase_vis:
                    ln, ld, n_deg, d_mm = view_normal_and_depth_loss(
                        v_posed_bl,
                        vn_bl,
                        obs,
                        phase_vis[obs["view_name"]],
                        depth_affine=phase_aff.get(obs["view_name"]),
                    )
                    loss_nd = loss_nd + (cfg.normal_weight * ln + cfg.depth_weight * ld)
                    if n_deg > 0:
                        phase_metrics[f"{obs['view_name']}_norm_med_deg"] = round(n_deg, 2)
                    if d_mm > 0:
                        phase_metrics[f"{obs['view_name']}_depth_med_mm"] = round(d_mm, 2)

            # Ray-lock constraint on previously locked views (free along depth ray, deadzone wiggle room in 2D!)
            loss_ray_lock = torch.tensor(0.0)
            for lr_entry in locked_rays:
                obs_l = lr_entry["obs"]
                v_idx_l = lr_entry["vidx"]
                uv_lock = lr_entry["uv_lock"]
                uv_now, _ = project_blender_pinhole_torch(
                    v_posed_bl[v_idx_l],
                    cam_pos=obs_l["cam_pos_t"],
                    right=obs_l["right_t"],
                    up=obs_l["up_t"],
                    fwd=obs_l["fwd_t"],
                    fx=obs_l["fx"],
                    cx=obs_l["cx"],
                    cy=obs_l["cy"],
                )
                drift = torch.linalg.norm(uv_now - uv_lock, dim=-1)
                excess = F.relu(drift - cfg.ray_lock_wiggle_px)
                loss_ray_lock = loss_ray_lock + (excess * excess).mean()

            # 1. Latent brush L2 penalty (prevents Adam from deconvolving the smooth filter!)
            loss_u_reg = ((u_coarse * 100.0) ** 2).mean() * 0.25 + ((u_mid * 100.0) ** 2).mean() * 0.85
            if use_fine:
                loss_u_reg = loss_u_reg + ((u_fine * 100.0) ** 2).mean() * 2.2

            # 2. Local curvature (Laplacian) preservation
            lap_now = torch.sparse.mm(diff_body.laplacian, v_curr_yup)
            lap_diff = (lap_now - lap_ref) * 1000.0
            lap_scale = 420.0 if has_normal_depth else 250.0
            loss_lap = ((lap_diff * lap_diff).sum(dim=-1) * detail_w * diff_body.skin_mask.float()).sum() / lap_scale

            # 3. Face normal orientation guard (hard barrier against triangle flips / creases!)
            fn_now = _unit_face_normals(v_curr_yup)
            ndot = (fn_now * fn_ref).sum(dim=-1)
            ndot_w = 10.0 if has_normal_depth else 25.0
            loss_normal = (1.0 - ndot).mean() * ndot_w + (F.relu(0.72 - ndot) ** 2).mean() * 8000.0

            # 4. Edge-stretch & compression guard (keeps max_stretch cleanly inside deformation gate!)
            elen_now = torch.linalg.norm(v_curr_yup[e_idx[:, 0]] - v_curr_yup[e_idx[:, 1]], dim=-1)
            rel_e = (elen_now - edge_len_ref) / torch.clamp(edge_len_ref, min=1e-4)
            loss_edge = (rel_e * rel_e).mean() * 220.0 + (F.relu(torch.abs(rel_e) - 0.12) ** 2).mean() * 12000.0

            total = (
                loss_sil
                + loss_lm
                + loss_nd
                + 2.4 * loss_ray_lock
                + loss_u_reg
                + loss_lap
                + loss_normal
                + loss_edge
            )
            total.backward()
            opt.step()

        # Lock 2D screen-plane ray coordinates of this phase's silhouette, landmarks, AND visible interior surface!
        with torch.no_grad():
            v_curr_yup = v_param_yup + _current_delta_v()
            v_posed_yup = diff_body.pose_lbs(v_curr_yup, j_param_yup, rv_pose_fixed, root_translation=root_trans_fixed)
            v_posed_bl = gnm_yup_to_blender_zup_torch(v_posed_yup)
            v_np = v_posed_bl.cpu().numpy()
            head_cut_z = float(v_np[diff_body.skin_mask_np, 2].max()) - 0.29
            for obs in active_obs:
                sv = _extract_occluding_silhouette_vertices(
                    v_np,
                    diff_body.skin_triangles_np,
                    diff_body.skin_int_edges,
                    diff_body.skin_adj_faces,
                    obs["cam_pos_t"].cpu().numpy(),
                    bottom_cut_z=head_cut_z if obs["region_mode"] == "head" else None,
                )
                parts = [sv]
                if obs["lm_body_idx"] is not None:
                    parts.append(obs["lm_body_idx"].cpu().numpy())
                if obs["view_name"] in phase_vis and len(phase_vis[obs["view_name"]]) > 0:
                    parts.append(phase_vis[obs["view_name"]])
                lock_idx = np.unique(np.concatenate(parts))
                if len(lock_idx) > 10:
                    idx_t = torch.tensor(lock_idx, dtype=torch.long, device=diff_body.device)
                    uv_l, _ = project_blender_pinhole_torch(
                        v_posed_bl[idx_t],
                        cam_pos=obs["cam_pos_t"],
                        right=obs["right_t"],
                        up=obs["up_t"],
                        fwd=obs["fwd_t"],
                        fx=obs["fx"],
                        cx=obs["cx"],
                        cy=obs["cy"],
                    )
                    locked_rays.append({"obs": obs, "vidx": idx_t, "uv_lock": uv_l.detach()})
            v_stage_raw = v_curr_yup.detach().cpu().numpy().astype(np.float64)
            stage_verts_yup[phase_name] = diff_body.couple_rigid_internal_parts(
                stage_verts_yup["stage_a"], v_stage_raw
            )
        stage_b_log[phase_name] = phase_metrics

    _run_ray_lock_phase("B1_front_lock", front_obs, cfg.stage_b1_front_steps, lr=0.0022)
    _run_ray_lock_phase("B2_profile_lock", profile_obs, cfg.stage_b2_profile_steps, lr=0.0018)
    _run_ray_lock_phase("B3_oblique_rear_refine", oblique_rear_obs, cfg.stage_b3_oblique_steps, lr=0.0014)

    # Final neutral sculpted vertices with rigid eye/teeth/tongue coupling
    with torch.no_grad():
        v_param_np = v_param_yup.detach().cpu().numpy().astype(np.float64)
        j_param_np = j_param_yup.detach().cpu().numpy().astype(np.float64)
        v_sculpt_raw = (v_param_yup + _current_delta_v()).detach().cpu().numpy().astype(np.float64)
        v_sculpt_np = diff_body.couple_rigid_internal_parts(v_param_np, v_sculpt_raw)

    # Verify mesh health against our deformation gate (0 inverted triangles, clean stretch)
    dg = evaluate_deformation_gate(
        v_param_np,
        v_sculpt_np,
        diff_body.skin_triangles_np,
        region="body" if has_full_views else "face",
        stage="sculpt",
    )
    dg_dict = {
        "passed": dg.passed,
        "max_stretch": round(float(dg.max_stretch), 4),
        "min_stretch": round(float(dg.min_stretch), 4),
        "inverted_triangles": int(dg.inverted_triangles),
        "min_normal_dot": round(float(dg.min_normal_dot), 4),
    }

    pose_out = {k: [round(float(x), 4) for x in v.detach().cpu().numpy()] for k, v in pose_params.items()}
    pose_out["root_translation"] = [round(float(x), 5) for x in root_trans_fixed.cpu().numpy()]
    cams_out = {o["view_name"]: o["cam_meta"] for o in obs_list}

    res = SculptResult(
        subject_id=subject_id,
        detail_tier=cfg.detail_tier,
        body_identity=eff_beta_final.cpu().numpy().astype(np.float64),
        neutral_parametric_vertices=v_param_np,
        neutral_sculpted_vertices=v_sculpt_np,
        neutral_joints_64=j_param_np,
        pose_rotvecs=pose_out,
        cameras=cams_out,
        stage_metrics={"stage_a": stage_a_log, "stage_b": stage_b_log},
        deformation_gate=dg_dict,
        stage_vertices=stage_verts_yup,
    )

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        npz_payload = {
            "body_identity": res.body_identity,
            "neutral_parametric_vertices": res.neutral_parametric_vertices,
            "neutral_sculpted_vertices": res.neutral_sculpted_vertices,
            "neutral_joints_64": res.neutral_joints_64,
            "pose_rotvecs_64": rv_pose_fixed.cpu().numpy().astype(np.float64),
            "root_translation": root_trans_fixed.cpu().numpy().astype(np.float64),
        }
        for sk, sv in stage_verts_yup.items():
            npz_payload[f"stage_verts_{sk}"] = sv
        np.savez_compressed(out / f"{subject_id}_sculpt.npz", **npz_payload)
        atomic_write_json(
            out / f"{subject_id}_sculpt.json",
            {
                "subject_id": subject_id,
                "detail_tier": cfg.detail_tier,
                "pose_rotvecs": res.pose_rotvecs,
                "cameras": res.cameras,
                "stage_metrics": res.stage_metrics,
                "deformation_gate": res.deformation_gate,
            },
        )
    return res


def evaluate_sculpt_3d_against_ground_truth(
    sculpt_result: SculptResult,
    ground_truth_npz: Path,
    *,
    pose_rotvecs_64: np.ndarray | None = None,
    root_translation: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure exact 3D surface error (mm) across Whole Body, Head, Ears, Torso, Hands, and Feet."""
    diff_body = DifferentiableGNMBody()
    v_t = torch.tensor(sculpt_result.neutral_sculpted_vertices, dtype=torch.float32)
    j_t = torch.tensor(sculpt_result.neutral_joints_64, dtype=torch.float32)
    if pose_rotvecs_64 is not None:
        rv_t = torch.tensor(pose_rotvecs_64, dtype=torch.float32)
        rt_t = torch.tensor(root_translation, dtype=torch.float32) if root_translation is not None else None
        v_eval_yup = diff_body.pose_lbs(v_t, j_t, rv_t, root_translation=rt_t).numpy().astype(np.float64)
    else:
        v_eval_yup = sculpt_result.neutral_sculpted_vertices.copy()

    gt = np.load(Path(ground_truth_npz), allow_pickle=True)
    if "vertices_gltf_m" in gt:
        gt_yup = np.asarray(gt["vertices_gltf_m"], dtype=np.float64)
    else:
        gv = np.asarray(gt[gt.files[0]], dtype=np.float64)
        gt_yup = np.column_stack([gv[:, 0], gv[:, 2], -gv[:, 1]]) if np.ptp(gv[:, 2]) > np.ptp(gv[:, 1]) else gv

    tree_gt = cKDTree(gt_yup)
    vg = diff_body.adapter.vertex_groups
    skin = vg["skin"] > 0.5
    y = v_eval_yup[:, 1]
    ymin = float(y[skin].min())

    regions = {
        "whole_body_skin": skin,
        "head": vg["head"] > 0.5,
        "face_hockey_mask": vg["hockey_mask"] > 0.5,
        "ears": vg["ears"] > 0.5,
        "hands": (vg["left_hand"] > 0.5) | (vg["right_hand"] > 0.5),
        "feet": skin & (y < ymin + 0.095),
        "torso_and_limbs": skin & ~(vg["head"] > 0.5) & ~(vg["left_hand"] > 0.5) & ~(vg["right_hand"] > 0.5) & ~(y < ymin + 0.095),
    }

    report: dict[str, Any] = {}
    for rname, mask in regions.items():
        pts = v_eval_yup[mask]
        if len(pts) == 0:
            continue
        d_mm = tree_gt.query(pts)[0] * 1000.0
        report[rname] = {
            "vertex_count": int(len(pts)),
            "median_mm": round(float(np.median(d_mm)), 2),
            "mean_mm": round(float(np.mean(d_mm)), 2),
            "p90_mm": round(float(np.percentile(d_mm, 90)), 2),
            "p95_mm": round(float(np.percentile(d_mm, 95)), 2),
        }
    return report
