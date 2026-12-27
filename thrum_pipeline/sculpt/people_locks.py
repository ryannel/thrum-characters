"""People Specialist Fork locks layered around the generic sparse Multires backbone on GNM Body v4.

Pipeline flow:
1. Stage A (Parametric GNM Body v4 + A-Pose + Camera Calibration):
   Fits decoupled `GNM` identity PCA, straight-limb A-pose, and bundle-adjusted
   cameras (supporting both orthographic turntable scans and perspective pinhole views).
2. Stage B0 (People Pre-Lock — Elastic Profile Ear Alignment):
   Cross-correlates high-pass predicted vs observed profile ear normals at physical
   0.6 mm/px scale and applies a diffeomorphic 12-step cranial `elastic_shift` with
   bilateral consensus and zero foldovers.
3. Stage B1..BL (Generic Backbone `run_progressive_multires_sculpt`):
   Runs asset-agnostic progressive Catmull-Clark `Level 0 -> Level 1 (-> Level 2)`
   1-DOF smooth-carrier `spsolve`/`cg` surface integration on `GNM Body v4`'s
   watertight `31,750`-vert / `31,748`-quad `SKIN` shell, with:
   - Protected `mouth_sock` & non-exterior `eye_sockets` (`freedom = 0`)
   - Soft Cauchy-weighted `GLR vit_large` facial/ear landmark anchors
   - Post-level eyeball globe clearance (`+0.6 mm` outside `EyeLeft`/`EyeRight`)
   - Rigid Kabsch coupling of `EyeLeft`, `EyeRight`, `Cornea*`, `TeethGums`, `Tongue`.
4. Clean clay GLB export at any Multires level (`Level 0` or `Level 1/2`) plus
   full `.blend` `Armature -> Multires` transfer via `multires_transfer.py`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import sparse

from ..contract import assert_not_holdout
from ..gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, GNMBodyAdapter, _kabsch_rigid
from ..receipts import atomic_write_json
from ..verify.geometry import evaluate_deformation_gate
from ..verify.likeness.camera_solve import extract_foreground_mask, solve_orbit_camera_from_silhouette
from ..verify.likeness.metrics import detect_glr_landmarks
from .eye_locks import (
    build_lacrimal_wet_edge_strip,
    extract_ordered_eyelid_rim,
    fit_eye_globe_sphere,
    fit_gnm_eyelid_aperture,
)
from .lbs_torch import DifferentiableGNMBody, gnm_yup_to_blender_zup_torch, rodrigues_batch
from .normal_depth import decode_depth_map, decode_normal_map
from .ray_lock_solver import (
    SculptConfig,
    _build_glr_to_body_index_map,
    _symmetric_pose_rotvecs,
    fit_whole_body_and_head_sculpt,
)
from .multiview_shell import run_dec18_multiview_shell_sculpt
from .sparse_multires import (
    CameraModel,
    LevelOptions,
    MultiresLevelResult,
    ViewSensor,
    catmull_clark_limit,
    compute_vertex_normals,
    oriented_area_ratio,
    quads_to_triangles,
    rasterize_triangle_id_and_depth,
    run_progressive_multires_sculpt,
    run_sequential_perspective_lock_sculpt,
    smooth_ramp,
    unit_vectors,
)


# ---------------------------------------------------------------------------
# Coordinate conversion & GNM watertight SKIN submesh helpers
# ---------------------------------------------------------------------------


def gnm_yup_to_blender_zup_np(verts_yup: np.ndarray) -> np.ndarray:
    """`(X, Y, Z)` Y-up -> `(X, -Z, Y)` Blender Z-up."""
    return np.stack([verts_yup[..., 0], -verts_yup[..., 2], verts_yup[..., 1]], axis=-1)


def blender_zup_to_gnm_yup_np(verts_bl: np.ndarray) -> np.ndarray:
    """`(X, Y, Z)` Blender Z-up -> `(X, Z, -Y)` Y-up / glTF."""
    return np.stack([verts_bl[..., 0], verts_bl[..., 2], -verts_bl[..., 1]], axis=-1)


@dataclass
class GNMSkinSubmesh:
    skin_vidx: np.ndarray            # (31750,) indices into full 37,105 GNM array
    full_to_skin: np.ndarray         # (37105,) int32 (-1 if non-skin)
    verts_bl: np.ndarray             # (31750, 3) Blender Z-up
    quads: np.ndarray                # (31748, 4) local skin quad indices
    groups: dict[str, np.ndarray]    # group_name -> (31750,) float64 weights


def extract_gnm_skin_submesh(adapter: GNMBodyAdapter, full_verts_yup: np.ndarray) -> GNMSkinSubmesh:
    """Extract `GNM Body v4`'s watertight 31,750-vert / 31,748-quad `SKIN` shell in Blender Z-up."""
    skin_mask = adapter.vertex_groups["skin"] > 0.5
    skin_vidx = np.flatnonzero(skin_mask).astype(np.int32)
    full_to_skin = np.full(adapter.num_vertices, -1, dtype=np.int32)
    full_to_skin[skin_vidx] = np.arange(len(skin_vidx), dtype=np.int32)

    q_keep = np.all(skin_mask[adapter.quads], axis=1)
    skin_quads = full_to_skin[adapter.quads[q_keep]].astype(np.int32)
    verts_bl = gnm_yup_to_blender_zup_np(full_verts_yup[skin_vidx])
    groups = {k: np.asarray(v[skin_vidx], dtype=np.float64) for k, v in adapter.vertex_groups.items()}
    return GNMSkinSubmesh(
        skin_vidx=skin_vidx,
        full_to_skin=full_to_skin,
        verts_bl=verts_bl,
        quads=skin_quads,
        groups=groups,
    )


def rigid_reattach_interior_parts(
    adapter: GNMBodyAdapter,
    ref_full_yup: np.ndarray,
    sculpted_full_yup: np.ndarray,
) -> np.ndarray:
    """Rigidly align eyes, corneas, dental arches, and tongue to sculpted facial anchors via Kabsch."""
    out = sculpted_full_yup.copy()
    pairings = [
        ("left_eye", "left_orbital_region"),
        ("right_eye", "right_orbital_region"),
        ("upper_teeth_and_gums", "upper_lip_region"),
        ("lower_teeth_and_gums", "lower_lip_region"),
        ("tongue", "lower_lip_region"),
    ]
    skin_ext = adapter.vertex_groups.get("skin_exterior", adapter.vertex_groups["skin"]) > 0.5
    for part_key, anchor_key in pairings:
        if part_key not in adapter.vertex_groups or anchor_key not in adapter.vertex_groups:
            continue
        p_mask = adapter.vertex_groups[part_key] > 0.5
        a_mask = (adapter.vertex_groups[anchor_key] > 0.5) & skin_ext
        if int(p_mask.sum()) < 4 or int(a_mask.sum()) < 8:
            continue
        R, t = _kabsch_rigid(ref_full_yup[a_mask], out[a_mask])
        out[p_mask] = ref_full_yup[p_mask] @ R.T + t[None, :]
        # Safety posterior recess on dental/tongue parts (-2.5 mm) so fine L1/L2 lip sculpting
        # never exposes teeth through closed lips, plus a subtle anatomical check on eyeballs
        # so the anterior globe sits cleanly behind the sculpted upper/lower eyelids!
        if part_key in ("upper_teeth_and_gums", "lower_teeth_and_gums", "tongue"):
            out[p_mask, 2] -= 0.0025
        elif part_key in ("left_eye", "right_eye"):
            # Ensure the rigid eye center aligns cleanly behind any recessed orbital lid skin
            e_pts = out[p_mask]
            orb_pts = out[a_mask]
            # If any upper-lid exterior skin above eye equator sits posterior to eye front-hemisphere,
            # recess the eyeball slightly along -Z (max 2.5 mm) so it never clips through the eyelid!
            e_cy = float(e_pts[:, 1].mean())
            e_cx = float(e_pts[:, 0].mean())
            e_cz = float(e_pts[:, 2].mean())
            e_rad = float(np.percentile(np.linalg.norm(e_pts - np.array([e_cx, e_cy, e_cz]), axis=1), 90))
            upper_lid = orb_pts[(orb_pts[:, 1] > e_cy + 0.004) & (np.abs(orb_pts[:, 0] - e_cx) < 0.011)]
            if len(upper_lid) >= 6:
                # Distance of upper lid points from eyeball center
                d_lid = np.linalg.norm(upper_lid - np.array([e_cx, e_cy, e_cz]), axis=1)
                pen = float((e_rad + 0.0008) - d_lid.min())
                if pen > 0.0:
                    out[p_mask, 2] -= min(0.0030, pen + 0.0004)
    return out


def enforce_eyeball_clearance(
    skin_verts_bl: np.ndarray,
    skin_groups: dict[str, np.ndarray],
    full_verts_yup: np.ndarray,
    adapter: GNMBodyAdapter,
    *,
    skin_exterior_mask: np.ndarray | None = None,
    clearance_m: float = 0.0007,
) -> tuple[np.ndarray, int]:
    """Push ONLY genuinely penetrating anterior exterior eyelid vertices outside the eyeball globe.

    Uses an algebraic sphere fit to `eye_interiors` (open anterior hemisphere) and requires
    an explicit `skin_exterior_mask` so interior `eye_sockets` backing vertices are NEVER pushed.
    """
    out = skin_verts_bl.copy()
    full_bl = gnm_yup_to_blender_zup_np(full_verts_yup)
    pushed = 0
    if skin_exterior_mask is None:
        if len(out) == len(skin_groups.get("skin_exterior", [])):
            ext_mask = skin_groups["skin_exterior"] > 0.85
        else:
            return out, 0
    else:
        ext_mask = np.asarray(skin_exterior_mask, dtype=np.float64) > 0.85

    for eye_key in ("left_eye", "right_eye"):
        if eye_key not in adapter.vertex_groups:
            continue
        e_mask = (adapter.vertex_groups[eye_key] > 0.5) & (
            adapter.vertex_groups.get("eye_interiors", adapter.vertex_groups[eye_key]) > 0.5
        )
        if int(e_mask.sum()) < 20:
            continue
        e_pts = full_bl[e_mask]
        A = np.column_stack([2.0 * e_pts, np.ones(len(e_pts))])
        rhs = np.einsum("ij,ij->i", e_pts, e_pts)
        sol, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
        center = sol[:3]
        radius = float(math.sqrt(max(1e-6, float(sol[3] + np.dot(center, center)))))
        if not (0.008 <= radius <= 0.015):
            continue
        target_r = radius + float(clearance_m)

        # Cover full anterior hemisphere + upper/lower lid crease (up to +2 mm behind equator)
        cand = np.flatnonzero(
            ext_mask
            & (np.linalg.norm(out - center[None, :], axis=1) < (target_r * 1.10))
            & (out[:, 1] < center[1] + 0.002)
        )
        if len(cand) == 0:
            continue
        vec = out[cand] - center[None, :]
        dist = np.linalg.norm(vec, axis=1)
        inside = (dist > 1e-5) & (dist < target_r)
        if np.any(inside):
            idx = cand[inside]
            out[idx] = center[None, :] + (vec[inside] / dist[inside, None]) * target_r
            pushed += int(inside.sum())
    return out, pushed


# ---------------------------------------------------------------------------
# People Pre-Lock 1: Elastic Profile Ear Alignment (ported cleanly)
# ---------------------------------------------------------------------------


def _highpass_normal_contrast(normal: np.ndarray, pitch_m: float) -> np.ndarray:
    """High-pass camera-space normal features at physical metre scale."""
    n = np.asarray(normal, np.float32)
    sigma = max(0.001 / max(1e-6, pitch_m), 0.7)
    a = cv2.GaussianBlur(n, (0, 0), sigma)
    b = cv2.GaussianBlur(a, (0, 0), max(2.0 * sigma, 0.007 / max(1e-6, pitch_m)))
    g = a - b
    return g / np.sqrt(0.025 + np.sum(g * g, axis=2, keepdims=True))


def register_normal_patch(
    predicted: np.ndarray,
    observed: np.ndarray,
    centre_uv: np.ndarray,
    pitch_m: float,
) -> tuple[np.ndarray, float, float]:
    """Bounded 2D translation + scale registration of high-pass normal patches at 0.6 mm/px."""
    sx, sy = float(centre_uv[0]), float(centre_uv[1])
    sample_m = 0.0006
    factor = sample_m / max(1e-6, float(pitch_m))
    gx, gy = np.meshgrid(
        np.arange(-115, 116, dtype=np.float32),
        np.arange(-108, 109, dtype=np.float32),
    )

    def _feat(img: np.ndarray) -> np.ndarray:
        patch = cv2.remap(
            img.astype(np.float32),
            sx + factor * gx,
            sy + factor * gy,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return _highpass_normal_contrast(patch, sample_m)

    ref = _feat(predicted)
    tgt = _feat(observed)
    if float(np.max(np.abs(ref))) < 0.08 or float(np.max(np.abs(tgt))) < 0.08:
        return np.zeros(2, dtype=np.float64), 1.0, 0.0

    px, py = 72, 36  # +/- 43.2 mm horizontally, +/- 21.6 mm vertically
    u, w = gx[py:-py, px:-px], gy[py:-py, px:-px]
    mass = np.exp(-0.5 * ((u / 32.0) ** 4 + (w / 54.0) ** 4)).astype(np.float32)
    norm = cv2.matchTemplate(np.sum(tgt * tgt, axis=2), mass, cv2.TM_CCORR)
    aa, bb = np.meshgrid(np.arange(-px, px + 1), np.arange(-py, py + 1))
    penalty = 0.08 * (aa / float(px)) ** 2 + 0.08 * (bb / float(py)) ** 2

    best_score = -1e9
    best_off = np.zeros(2, dtype=np.float64)
    best_scale = 1.0
    for sc in (0.88, 0.94, 1.0, 1.06, 1.12, 1.18, 1.24):
        patch = cv2.remap(
            ref,
            (u / sc + 115.0).astype(np.float32),
            (w / sc + 108.0).astype(np.float32),
            cv2.INTER_LINEAR,
        )
        weighted = patch * mass[:, :, None]
        length = float(np.sum(patch * weighted))
        if length < 1e-5:
            continue
        # Sum per-channel CCORR
        cc = (
            cv2.matchTemplate(tgt[:, :, 0], weighted[:, :, 0], cv2.TM_CCORR)
            + cv2.matchTemplate(tgt[:, :, 1], weighted[:, :, 1], cv2.TM_CCORR)
            + cv2.matchTemplate(tgt[:, :, 2], weighted[:, :, 2], cv2.TM_CCORR)
        )
        score_map = cc / np.sqrt(np.maximum(1e-5, length * norm))
        val_map = score_map - penalty - 0.035 * ((sc - 1.0) / 0.25) ** 2
        j, i = np.unravel_index(int(np.argmax(val_map)), val_map.shape)
        if float(val_map[j, i]) > best_score:
            best_score = float(val_map[j, i])
            best_off = np.array([aa[j, i], bb[j, i]], dtype=np.float64) * factor
            best_scale = float(sc)

    if best_score < 0.25:
        return np.zeros(2, dtype=np.float64), 1.0, max(0.0, best_score)
    return best_off, best_scale, best_score


def elastic_ear_shift_zup(
    verts_bl: np.ndarray,
    centre_bl: np.ndarray,
    shift_bl: np.ndarray,
    scale: float,
    amount: float = 0.88,
) -> np.ndarray:
    """12-step diffeomorphic elastic shift & scale over one ear/cranium side in Blender Z-up."""
    if not (0.72 <= scale <= 1.38 and 0.0 <= amount <= 1.0):
        return verts_bl.copy()
    if float(np.linalg.norm(shift_bl)) >= 0.042:
        shift_bl = shift_bl * (0.041 / float(np.linalg.norm(shift_bl)))
    p = verts_bl.copy()
    for step in range(12):
        c = centre_bl + shift_bl * (step / 12.0) * amount
        r = p - c[None, :]
        # Ellipsoid in Blender Z-up: X=left/right (44mm), Y=front/back (44mm), Z=up/down (69mm)
        dist = np.sqrt((r[:, 0] / 0.044) ** 2 + (r[:, 1] / 0.044) ** 2 + (r[:, 2] / 0.069) ** 2)
        w = smooth_ramp(1.70, 0.47, dist)
        scale_w = smooth_ramp(1.09, 0.45, dist)
        motion = np.broadcast_to(shift_bl[None, :], p.shape).copy()
        # Scale in the sagittal (Y, Z) profile plane around the ear center
        motion[:, 1] += math.log(scale) * r[:, 1] * scale_w
        motion[:, 2] += math.log(scale) * r[:, 2] * scale_w
        p = p + motion * (w * amount / 12.0)[:, None]
    return p


def _render_sensor_normal_image(verts_bl: np.ndarray, quads: np.ndarray, sensor: ViewSensor) -> np.ndarray:
    tris = quads_to_triangles(quads)
    tri_buf, _ = rasterize_triangle_id_and_depth(verts_bl, tris, sensor.cam)
    vn = compute_vertex_normals(verts_bl, quads)
    h, w = sensor.cam.height, sensor.cam.width
    out = np.zeros((h, w, 3), dtype=np.float32)
    ys, xs = np.nonzero(tri_buf >= 0)
    if len(xs) > 0:
        t_v = tris[tri_buf[ys, xs]]
        nw = unit_vectors(vn[t_v[:, 0]] + vn[t_v[:, 1]] + vn[t_v[:, 2]])
        out[ys, xs] = unit_vectors(sensor.cam.world_normals_to_cam(nw)).astype(np.float32)
    return out


def align_profile_ears(
    skin_verts_bl: np.ndarray,
    skin_quads: np.ndarray,
    skin_groups: dict[str, np.ndarray],
    profile_sensors: dict[str, ViewSensor],
    *,
    strength: float = 0.88,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Register left & right 3D ears to profile normal maps and apply smooth elastic alignment."""
    ears = skin_groups.get("ears")
    if ears is None or not profile_sensors:
        return skin_verts_bl.copy(), {"applied": False, "reason": "no_profile_sensors_or_ear_group"}

    ear_mask = ears > 0.5
    probes: dict[str, dict[str, Any]] = {}
    for side, sensor in profile_sensors.items():
        if sensor.normal_cam is None:
            continue
        # Left ear has +X in Blender Z-up (`west` view, +90°); right ear has -X (`east` view, -90°).
        side_mask = ear_mask & (skin_verts_bl[:, 0] > 0.0 if side == "left" else skin_verts_bl[:, 0] < 0.0)
        if int(side_mask.sum()) < 15:
            continue
        anchor = skin_verts_bl[side_mask].mean(axis=0)
        pred_n = _render_sensor_normal_image(skin_verts_bl, skin_quads, sensor)
        pts3 = np.array([anchor, anchor + [0.0, 0.001, 0.0], anchor + [0.0, 0.0, 0.001]], dtype=np.float64)
        uv3, _ = sensor.cam.project(pts3)
        jac = (uv3[1:] - uv3[0]).T  # (2, 2): maps (dy_mm, dz_mm) -> (du_px, dv_px)
        px_per_mm = 0.5 * (float(np.linalg.norm(jac[:, 0])) + float(np.linalg.norm(jac[:, 1])))
        if px_per_mm < 1e-4 or float(np.linalg.cond(jac)) > 4.0:
            continue
        pitch_m = 0.001 / px_per_mm
        off_px, sc, corr = register_normal_patch(pred_n, sensor.normal_cam, uv3[0], pitch_m)
        dy_dz_mm = np.linalg.solve(jac, off_px)
        probes[side] = {
            "corr": round(float(corr), 4),
            "scale": round(float(sc), 4),
            "dy_dz_mm": [round(float(dy_dz_mm[0]), 3), round(float(dy_dz_mm[1]), 3)],
            "anchor_bl": anchor.tolist(),
        }

    if not probes:
        return skin_verts_bl.copy(), {"applied": False, "reason": "no_valid_ear_probes"}

    # Bilateral consensus to reject single-view AI ear jitter while preserving natural asymmetry
    rows = list(probes.values())
    confs = np.array([max(0.0, p["corr"] - 0.25) for p in rows], dtype=np.float64)
    if float(confs.sum()) <= 0.0:
        return skin_verts_bl.copy(), {"applied": False, "probes": probes, "reason": "low_corr"}
    w = confs / confs.sum()
    mean_dy_dz = np.asarray([p["dy_dz_mm"] for p in rows], dtype=np.float64).T @ w
    mean_sc = float(np.asarray([p["scale"] for p in rows], dtype=np.float64) @ w)

    out = skin_verts_bl.copy()
    applied_shifts: dict[str, Any] = {}
    for side, p in probes.items():
        d = np.asarray(p["dy_dz_mm"], dtype=np.float64) - mean_dy_dz
        res = d * (0.8 / math.sqrt(1.0 + (float(np.linalg.norm(d)) / 2.0) ** 2)) if p["corr"] >= 0.25 else np.zeros(2)
        dy_dz = mean_dy_dz + res
        sc = float(0.82 * mean_sc + 0.18 * p["scale"])
        shift_bl = np.array([0.0, dy_dz[0] * 0.001, dy_dz[1] * 0.001], dtype=np.float64)
        cand = elastic_ear_shift_zup(out, np.asarray(p["anchor_bl"]), shift_bl, sc, amount=strength)
        ratios = oriented_area_ratio(out, cand, quads_to_triangles(skin_quads))
        if float(ratios.min()) >= 0.25:
            out = cand
            applied_shifts[side] = {
                "corr": p["corr"],
                "scale": round(sc, 4),
                "dy_dz_mm": [round(float(dy_dz[0]), 2), round(float(dy_dz[1]), 2)],
                "min_area_ratio": round(float(ratios.min()), 4),
            }
        else:
            applied_shifts[side] = {"skipped_foldover": True, "min_area_ratio": round(float(ratios.min()), 4)}

    return out, {"applied": bool(applied_shifts), "shifts": applied_shifts}


# ---------------------------------------------------------------------------
# Freedom mask, normal-map sign verification, and GLR 2D-to-1DOF anchors
# ---------------------------------------------------------------------------


def compute_people_freedom_mask(
    skin_verts_bl: np.ndarray,
    skin_groups: dict[str, np.ndarray],
    *,
    scope: str = "head",
    head_cut_z: float | None = None,
    freeze_cavities: bool = True,
) -> np.ndarray:
    """Compute per-vertex `[0, 1]` freedom weights for the 1-DOF sparse surface solve.

    Interior cavities (`mouth_sock`, non-exterior `eye_sockets`, inner nostrils) are pinned in the
    1-DOF scalar solve (`freeze_cavities=True`) so biharmonic `L^2` curvature continuation NEVER
    overshoots them through the lips/chin/eyelids; `SparseSurfaceIntegrator(cavity_mask=...)` then
    carries them smoothly in 3D via pure harmonic interpolation (strict maximum principle) on
    every single iteration with zero 1-edge cliff and zero pokethrough!
    """
    n = len(skin_verts_bl)
    free = np.ones(n, dtype=np.float64)

    if freeze_cavities:
        if "mouth_sock" in skin_groups:
            free *= 1.0 - np.clip(skin_groups["mouth_sock"], 0.0, 1.0)
        if "skin_exterior" in skin_groups:
            free *= np.clip(skin_groups["skin_exterior"], 0.0, 1.0)
        if "eye_sockets" in skin_groups:
            free *= 1.0 - 0.35 * np.clip(skin_groups["eye_sockets"], 0.0, 1.0)

    if scope == "head":
        z_max = float(skin_verts_bl[:, 2].max())
        cut_z = float(head_cut_z) if head_cut_z is not None else (z_max - 0.265)
        # Smooth ramp across lower neck so torso/shoulders remain pure smooth parametric GNM
        free *= smooth_ramp(cut_z - 0.045, cut_z + 0.015, skin_verts_bl[:, 2])
    else:
        # Full body: protect delicate open fingers from thin-web inversion while keeping palms/feet crisp
        hand_d = np.zeros(n, dtype=np.float64)
        for k in ("left_hand", "right_hand"):
            if k in skin_groups:
                hand_d = np.maximum(hand_d, skin_groups[k])
        foot_d = skin_groups["feet_bases"] if "feet_bases" in skin_groups else np.zeros(n, dtype=np.float64)
        free *= 1.0 - 0.55 * smooth_ramp(0.25, 0.85, hand_d)
        free *= 1.0 - 0.08 * smooth_ramp(0.25, 0.85, foot_d)

    return np.clip(free, 0.0, 1.0)


def harmonic_follow_cavities(
    ref_verts: np.ndarray,
    sculpted_verts: np.ndarray,
    quads: np.ndarray,
    interior_mask: np.ndarray,
) -> np.ndarray:
    """Carry interior cavity vertices (`mouth_sock`, `eye_sockets`, inner nostrils) smoothly in 3D.

    Solves the 3D discrete harmonic equation `L_ii dV_i = -L_ie dV_e` so interior cavities translate
    smoothly with the exterior lip/eyelid/nostril boundary without any inward-normal pokethrough
    or boundary edge stretching!
    """
    from .sparse_multires import edge_incidence, solve_spd_linear

    interior = np.asarray(interior_mask, dtype=bool)
    if not np.any(interior) or np.all(interior):
        return sculpted_verts.copy()
    _, _, D = edge_incidence(quads, len(ref_verts))
    L = (D.T @ D).tocsr()
    dv = sculpted_verts - ref_verts
    ext = ~interior
    L_ii = L[interior, :][:, interior] + sparse.eye(int(interior.sum()), format="csr") * 1e-6
    rhs = -(L[interior, :][:, ext] @ dv[ext])
    dv_int = solve_spd_linear(L_ii, rhs)
    out = sculpted_verts.copy()
    out[interior] = ref_verts[interior] + dv_int
    return out


def auto_orient_normal_map(
    n_cam_obs: np.ndarray,
    verts_bl: np.ndarray,
    quads: np.ndarray,
    cam: CameraModel,
    mask: np.ndarray,
) -> tuple[np.ndarray, tuple[float, float], float]:
    """Auto-detect `(sign_x, sign_y)` of camera-space normal map against the Stage A mesh."""
    tris = quads_to_triangles(quads)
    tri_buf, _ = rasterize_triangle_id_and_depth(verts_bl, tris, cam)
    valid = (tri_buf >= 0) & mask
    ys, xs = np.nonzero(valid)
    if len(xs) < 80:
        return n_cam_obs, (1.0, 1.0), 0.0
    if len(xs) > 4000:
        step = max(1, len(xs) // 4000)
        ys, xs = ys[::step], xs[::step]
    vn = compute_vertex_normals(verts_bl, quads)
    t_v = tris[tri_buf[ys, xs]]
    nw = unit_vectors(vn[t_v[:, 0]] + vn[t_v[:, 1]] + vn[t_v[:, 2]])
    n_mesh = unit_vectors(cam.world_normals_to_cam(nw))
    n_obs = n_cam_obs[ys, xs]

    sloped = (np.abs(n_mesh[:, 0]) > 0.20) | (np.abs(n_mesh[:, 1]) > 0.20)
    if int(sloped.sum()) < 40:
        sloped = np.ones(len(xs), dtype=bool)

    best_score = -1e9
    best_sign = (1.0, 1.0)
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            cand = n_obs[sloped] * np.array([sx, sy, 1.0])
            sc = float(np.mean(np.einsum("ij,ij->i", n_mesh[sloped], cand)))
            if sc > best_score:
                best_score = sc
                best_sign = (sx, sy)
    out = n_cam_obs.copy()
    out[..., 0] *= best_sign[0]
    out[..., 1] *= best_sign[1]
    return out, best_sign, best_score


def build_glr_1dof_terms(
    glr_obs: list[dict[str, Any]],
    cur_verts_bl: np.ndarray,
    n0: np.ndarray,
    *,
    gain: float = 0.015,
) -> list[tuple[sparse.csr_matrix, np.ndarray, np.ndarray]]:
    """Convert 2D `GLR vit_large` landmarks into soft Cauchy-weighted 1-DOF linear terms."""
    if not glr_obs or gain <= 0.0:
        return []
    num_v = len(cur_verts_bl)
    terms: list[tuple[sparse.csr_matrix, np.ndarray, np.ndarray]] = []
    for item in glr_obs:
        cam: CameraModel = item["cam"]
        s_idx: np.ndarray = item["skin_lidx"]
        tgt_uv: np.ndarray = item["lm_uv"]
        lm_w: np.ndarray = item["lm_w"]
        # Original Level 0 vertex indices stay at 0..N_0-1 across all Catmull-Clark levels!
        uv_pred, _ = cam.project(cur_verts_bl[s_idx])
        duv_ds, ppm = cam.uv_derivative_along_dir(cur_verts_bl[s_idx], n0[s_idx])
        duv_m = duv_ds / np.maximum(1e-4, ppm[:, None])  # (M, 2) dimensionless
        err_m = (tgt_uv - uv_pred) / np.maximum(1e-4, ppm[:, None])  # (M, 2) desired shift in m

        # Project residual along each landmark's 1-DOF screen motion direction
        mag = np.linalg.norm(duv_m, axis=1)
        keep = mag > 0.15
        if int(keep.sum()) < 8:
            continue
        k_idx = s_idx[keep]
        dir_2d = duv_m[keep] / mag[keep, None]
        sens = mag[keep]
        dd_m = np.einsum("ij,ij->i", err_m[keep], dir_2d)
        # Robust Cauchy weight (6 mm scale) so occluded landmarks never pinch
        w_row = gain * lm_w[keep] / (1.0 + (dd_m / 0.006) ** 2)
        rows = np.arange(len(k_idx), dtype=np.int32)
        B = sparse.csr_matrix((sens, (rows, k_idx)), shape=(len(k_idx), num_v))
        terms.append((B, dd_m, w_row))
    return terms


# ---------------------------------------------------------------------------
# Fast Clay GLB Exporter (Level 0 or Level 1/2 Multires + Rigid Interior Parts)
# ---------------------------------------------------------------------------


def export_multires_clay_glb(
    out_glb_path: Path,
    adapter: GNMBodyAdapter,
    skin_verts_bl: np.ndarray,
    skin_quads: np.ndarray,
    full_verts_yup: np.ndarray,
    *,
    apply_limit_surface: bool = False,
    include_wet_edge: bool = True,
) -> Path:
    """Export clean bare-clay GLB (glTF Y-up) with Multires skin, wet-edge meniscus, and rigid eyes/teeth."""
    import trimesh

    v_skin_bl = catmull_clark_limit(skin_verts_bl, skin_quads) if apply_limit_surface else skin_verts_bl
    v_skin_yup = blender_zup_to_gnm_yup_np(v_skin_bl)
    f_skin = quads_to_triangles(skin_quads)

    mat_skin = trimesh.visual.material.PBRMaterial(
        name="ClaySkin",
        baseColorFactor=[186, 182, 176, 255],
        metallicFactor=0.0,
        roughnessFactor=0.62,
    )
    scene = trimesh.Scene()
    body_mesh = trimesh.Trimesh(vertices=v_skin_yup, faces=f_skin, process=False)
    body_mesh.visual = trimesh.visual.TextureVisuals(material=mat_skin)
    scene.add_geometry(body_mesh, node_name="Body", geom_name="Body")

    # Add rigid interior eyes/teeth/tongue (skip transparent corneas in bare clay!)
    parts = adapter.split_parts(vertices_override=full_verts_yup)
    mat_eye = trimesh.visual.material.PBRMaterial(
        name="ClayEye",
        baseColorFactor=[200, 198, 195, 255],
        metallicFactor=0.0,
        roughnessFactor=0.45,
    )
    for pname in ("EyeLeft", "EyeRight", "UpperTeethGums", "LowerTeethGums", "Tongue"):
        if pname not in parts:
            continue
        pm = parts[pname]
        if len(pm.quads) == 0:
            continue
        m = trimesh.Trimesh(vertices=pm.vertices, faces=quads_to_triangles(pm.quads), process=False)
        m.visual = trimesh.visual.TextureVisuals(material=mat_eye if "Eye" in pname else mat_skin)
        scene.add_geometry(m, node_name=pname, geom_name=pname)

    # Physical 3-strip lacrimal wet-edge / tear meniscus bridging eyelid rim flush onto eyeballs
    if include_wet_edge:
        sub0 = extract_gnm_skin_submesh(adapter, full_verts_yup)
        full_bl = gnm_yup_to_blender_zup_np(full_verts_yup)
        mat_wet = trimesh.visual.material.PBRMaterial(
            name="ClayWetEdge",
            baseColorFactor=[192, 184, 182, 255],
            metallicFactor=0.0,
            roughnessFactor=0.22,
        )
        for side, ekey in (("left", "left_eye"), ("right", "right_eye")):
            em = (adapter.vertex_groups[ekey] > 0.5) & (adapter.vertex_groups["eye_interiors"] > 0.5)
            if int(em.sum()) < 16:
                continue
            center, rad = fit_eye_globe_sphere(full_bl[em])
            if not (0.008 <= rad <= 0.015):
                continue
            rim = extract_ordered_eyelid_rim(sub0.verts_bl, sub0.quads, sub0.groups, center, side=side)
            if len(rim) < 12:
                continue
            # Use the sculpted base-level positions (indices 0..N_0-1 live at the front of v_skin_bl!)
            strip = build_lacrimal_wet_edge_strip(v_skin_bl[rim], center, rad, side=side)
            wm = trimesh.Trimesh(
                vertices=blender_zup_to_gnm_yup_np(strip["vertices_bl"]),
                faces=quads_to_triangles(strip["quads"]),
                process=False,
            )
            wm.visual = trimesh.visual.TextureVisuals(material=mat_wet)
            node = f"LidMargin{side.capitalize()}"
            scene.add_geometry(wm, node_name=node, geom_name=node)

    out_glb_path = Path(out_glb_path)
    out_glb_path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(out_glb_path), file_type="glb")
    return out_glb_path


# ---------------------------------------------------------------------------
# End-to-End Unified GNM Multires Sculpt Pipeline
# ---------------------------------------------------------------------------


@dataclass
class MultiresSculptResult:
    subject_id: str
    scope: str
    levels: int
    body_identity: np.ndarray
    parametric_full_yup: np.ndarray
    level0_full_yup: np.ndarray
    level0_posed_yup: np.ndarray
    level_results: list[MultiresLevelResult]
    cameras: dict[str, dict[str, Any]]
    ear_alignment: dict[str, Any]
    eyelid_aperture: dict[str, Any]
    eyeball_clearance_pushed: dict[str, int]
    deformation_gate: dict[str, Any]
    pose_rotvecs: dict[str, list[float]] = field(default_factory=dict)
    lock_audit: dict[str, Any] = field(default_factory=dict)


def _solve_ortho_head_cameras(
    adapter: GNMBodyAdapter,
    v_init_bl: np.ndarray,
    skin_quads: np.ndarray,
    view_specs: list[dict[str, Any]],
    *,
    work_res: int = 512,
    glr_preset: str = "vit_large",
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Calibrate a shared orthographic turntable camera rig (`ortho_scale_m`, `target_blender_m`) from front GLR + masks."""
    glr_slots, body_lidx = _build_glr_to_body_index_map(adapter, glr_preset)
    front_specs = [s for s in view_specs if str(s.get("view_kind", "")) == "front"]
    if not front_specs:
        raise ValueError("Ortho head camera calibration requires a `front` view")
    fspec = front_specs[0]
    img_pil = Image.open(fspec["image_path"])
    rgb = cv2.resize(np.asarray(img_pil.convert("RGB"), dtype=np.uint8), (work_res, work_res), interpolation=cv2.INTER_AREA)
    coords, sigmas, _ = detect_glr_landmarks(rgb, preset=glr_preset)
    if coords is None:
        raise ValueError("GLR landmark detection failed on front view during ortho calibration")
    lm_uv = coords[glr_slots].astype(np.float64)
    lm_w = np.clip(1.0 / np.maximum(sigmas[glr_slots].astype(np.float64), 1.5), 0.05, 0.70)

    # Exact closed-form orthographic fit on front landmarks: u = s*(x - tx) + cx, v = -s*(z - tz) + cy
    p3 = v_init_bl[body_lidx]  # (M, 3) Blender Z-up (front looks along +Y -> X right, Z up)
    wn = lm_w / np.maximum(1e-8, lm_w.sum())
    x_bar = float(np.sum(wn * p3[:, 0]))
    z_bar = float(np.sum(wn * p3[:, 2]))
    u_bar = float(np.sum(wn * lm_uv[:, 0]))
    v_bar = float(np.sum(wn * lm_uv[:, 1]))

    dx = p3[:, 0] - x_bar
    dz = p3[:, 2] - z_bar
    du = lm_uv[:, 0] - u_bar
    dv = -(lm_uv[:, 1] - v_bar)  # flip Y because screen v increases downward
    px_per_m = float(np.sum(wn * (dx * du + dz * dv)) / max(1e-8, np.sum(wn * (dx * dx + dz * dz))))
    ortho_scale_m = float(work_res) / max(1e-3, px_per_m)

    cx = work_res * 0.5
    cy = work_res * 0.5
    tx = x_bar - (u_bar - cx) / px_per_m
    tz = z_bar + (v_bar - cy) / px_per_m
    # Center turntable Y at the cranium midpoint (between ear & nose)
    ear_m = adapter.vertex_groups["ears"] > 0.5
    head_m = adapter.vertex_groups["head"] > 0.5
    ty = float(np.median(v_init_bl[ear_m, 1])) if np.any(ear_m) else float(np.median(v_init_bl[head_m, 1]))

    cameras: dict[str, dict[str, Any]] = {}
    for spec in view_specs:
        vname = str(spec["view_name"])
        if spec.get("known_camera"):
            cameras[vname] = dict(spec["known_camera"])
            continue
        if bool(spec.get("independent_ortho", False)) and str(spec.get("view_kind", "")) == "front":
            im2 = Image.open(spec["image_path"])
            rgb2 = cv2.resize(np.asarray(im2.convert("RGB"), dtype=np.uint8), (work_res, work_res), interpolation=cv2.INTER_AREA)
            c2, s2, _ = detect_glr_landmarks(rgb2, preset=glr_preset)
            if c2 is not None:
                uv2 = c2[glr_slots].astype(np.float64)
                w2 = np.clip(1.0 / np.maximum(s2[glr_slots].astype(np.float64), 1.5), 0.05, 0.70)
                wn2 = w2 / np.maximum(1e-8, w2.sum())
                xb2, zb2 = float(np.sum(wn2 * p3[:, 0])), float(np.sum(wn2 * p3[:, 2]))
                ub2, vb2 = float(np.sum(wn2 * uv2[:, 0])), float(np.sum(wn2 * uv2[:, 1]))
                dx2, dz2 = p3[:, 0] - xb2, p3[:, 2] - zb2
                du2, dv2 = uv2[:, 0] - ub2, -(uv2[:, 1] - vb2)
                ppm2 = float(np.sum(wn2 * (dx2 * du2 + dz2 * dv2)) / max(1e-8, np.sum(wn2 * (dx2 * dx2 + dz2 * dz2))))
                os2 = float(work_res) / max(1e-3, ppm2)
                tx2 = xb2 - (ub2 - cx) / ppm2
                tz2 = zb2 + (vb2 - cy) / ppm2
                cameras[vname] = {
                    "camera_mode": "ortho",
                    "azimuth_deg": 0.0,
                    "elevation_deg": 0.0,
                    "distance_m": 1.2,
                    "ortho_scale_m": round(os2, 5),
                    "target_blender_m": [round(tx2, 5), round(ty, 5), round(tz2, 5)],
                }
                continue
        cameras[vname] = {
            "camera_mode": "ortho",
            "azimuth_deg": float(spec.get("nominal_azimuth_deg", 0.0)),
            "elevation_deg": float(spec.get("nominal_elevation_deg", 0.0)),
            "distance_m": 1.2,
            "ortho_scale_m": round(ortho_scale_m, 5),
            "target_blender_m": [round(tx, 5), round(ty, 5), round(tz, 5)],
        }
    return cameras, {"glr_slots": glr_slots, "body_lidx": body_lidx}


def _refine_ortho_profile_target_y(
    v_bl: np.ndarray,
    skin_quads: np.ndarray,
    cameras: dict[str, dict[str, Any]],
    view_specs: list[dict[str, Any]],
    *,
    work_res: int = 512,
    bottom_crop_frac: float = 0.82,
) -> dict[str, dict[str, Any]]:
    """Align shared turntable center Y (front-back depth) using profile masks (`west`/`east`)."""
    prof = [s for s in view_specs if str(s.get("view_kind", "")) == "profile"]
    if not prof:
        return cameras
    tris = quads_to_triangles(skin_quads)
    base_ty = float(cameras[str(prof[0]["view_name"])]["target_blender_m"][1])
    masks = {}
    dims = {}
    for s in prof:
        vn = str(s["view_name"])
        raw = np.asarray(Image.open(s["image_path"]), dtype=np.uint8)
        exp = np.asarray(Image.open(s["mask_path"]).convert("L"), dtype=np.uint8) if s.get("mask_path") and Path(s["mask_path"]).is_file() else None
        m = extract_foreground_mask(raw, explicit_mask=exp)
        rh, rw = m.shape[:2]
        sc = work_res / float(max(rh, rw))
        w = max(128, int(round(rw * sc)))
        h = max(128, int(round(rh * sc)))
        m = cv2.resize(m.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
        cut_y = int(round(h * bottom_crop_frac))
        if cut_y < h:
            m[cut_y:, :] = False
        masks[vn] = m
        dims[vn] = (w, h, cut_y)

    best_dy = 0.0
    best_iou = -1.0
    for dy in np.linspace(-0.08, 0.08, 33):
        ious = []
        for s in prof:
            vn = str(s["view_name"])
            w, h, cut_y = dims[vn]
            cs = dict(cameras[vn])
            tgt = list(cs["target_blender_m"])
            tgt[1] = base_ty + float(dy)
            cs["target_blender_m"] = tgt
            cam = CameraModel.from_orbit_dict(cs, width=w, height=h)
            tbuf, _ = rasterize_triangle_id_and_depth(v_bl, tris, cam)
            hit = tbuf >= 0
            if cut_y < h:
                hit[cut_y:, :] = False
            m = masks[vn]
            ious.append(float((hit & m).sum()) / max(1, int((hit | m).sum())))
        score = float(np.mean(ious))
        if score > best_iou:
            best_iou = score
            best_dy = float(dy)

    out = {}
    for vn, cs in cameras.items():
        c2 = dict(cs)
        if c2.get("camera_mode") == "ortho":
            tgt = list(c2["target_blender_m"])
            tgt[1] = round(base_ty + best_dy, 5)
            c2["target_blender_m"] = tgt
        out[vn] = c2
    return out


def _solve_ortho_body_cameras(
    v_posed_bl: np.ndarray,
    skin_quads: np.ndarray,
    view_specs: list[dict[str, Any]],
    *,
    work_res: int = 512,
) -> dict[str, dict[str, Any]]:
    """Calibrate a shared orthographic full-body turntable camera from front/profile masks."""
    front_specs = [s for s in view_specs if str(s.get("view_kind", "")) == "front"]
    if not front_specs:
        raise ValueError("Ortho body camera calibration requires a `front` view")
    fspec = front_specs[0]
    raw = np.asarray(Image.open(fspec["image_path"]), dtype=np.uint8)
    exp = (
        np.asarray(Image.open(fspec["mask_path"]).convert("L"), dtype=np.uint8)
        if fspec.get("mask_path") and Path(fspec["mask_path"]).is_file()
        else None
    )
    m_full = extract_foreground_mask(raw, explicit_mask=exp)
    rh, rw = m_full.shape[:2]
    sc = work_res / float(max(rh, rw))
    w = max(128, int(round(rw * sc)))
    h = max(128, int(round(rh * sc)))
    m = cv2.resize(m_full.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    ys, xs = np.nonzero(m)
    y_top, y_bot = float(ys.min()), float(ys.max())
    x_mid = 0.5 * (float(xs.min()) + float(xs.max()))
    y_mid = 0.5 * (y_top + y_bot)

    z_min, z_max = float(v_posed_bl[:, 2].min()), float(v_posed_bl[:, 2].max())
    x_3d_mid = 0.5 * (float(v_posed_bl[:, 0].min()) + float(v_posed_bl[:, 0].max()))
    z_3d_mid = 0.5 * (z_min + z_max)
    y_3d_mid = float(np.median(v_posed_bl[:, 1]))

    px_per_m = (y_bot - y_top) / max(0.2, z_max - z_min)
    ortho_scale_m = float(w) / max(1e-3, px_per_m)
    tx = x_3d_mid - (x_mid - w * 0.5) / px_per_m
    tz = z_3d_mid + (y_mid - h * 0.5) / px_per_m

    cameras: dict[str, dict[str, Any]] = {}
    for spec in view_specs:
        vn = str(spec["view_name"])
        if spec.get("known_camera"):
            cameras[vn] = dict(spec["known_camera"])
            continue
        cameras[vn] = {
            "camera_mode": "ortho",
            "azimuth_deg": float(spec.get("nominal_azimuth_deg", 0.0)),
            "elevation_deg": float(spec.get("nominal_elevation_deg", 0.0)),
            "distance_m": 4.0,
            "ortho_scale_m": round(ortho_scale_m, 5),
            "target_blender_m": [round(tx, 5), round(y_3d_mid, 5), round(tz, 5)],
        }
    cameras = _refine_ortho_profile_target_y(
        v_posed_bl, skin_quads, cameras, view_specs, work_res=min(384, work_res), bottom_crop_frac=1.0
    )

    # For oblique 3/4 views (`±45°`, `±135°`), refine exact azimuth (±24°) and horizontal centering
    # along the camera's right vector so slight AI turntable angle drift never causes silhouette ghosting!
    obliques = [s for s in view_specs if str(s.get("view_kind", "")) == "oblique" and not s.get("known_camera")]
    if obliques:
        tris = quads_to_triangles(skin_quads)
        r_w = min(256, w)
        r_h = max(128, int(round(h * (r_w / float(w)))))
        for s in obliques:
            vn = str(s["view_name"])
            raw_o = np.asarray(Image.open(s["image_path"]), dtype=np.uint8)
            exp_o = (
                np.asarray(Image.open(s["mask_path"]).convert("L"), dtype=np.uint8)
                if s.get("mask_path") and Path(s["mask_path"]).is_file()
                else None
            )
            mo_full = extract_foreground_mask(raw_o, explicit_mask=exp_o)
            mo = cv2.resize(mo_full.astype(np.uint8) * 255, (r_w, r_h), interpolation=cv2.INTER_NEAREST) > 127
            ys_o, xs_o = np.nonzero(mo)
            if len(xs_o) < 50:
                continue
            cx_obs = float(xs_o.mean())
            nom_az = float(s.get("nominal_azimuth_deg", cameras[vn]["azimuth_deg"]))
            base_tgt = np.asarray(cameras[vn]["target_blender_m"], dtype=np.float64)
            best_iou = -1.0
            best_az = nom_az
            best_tgt = base_tgt.copy()
            ppm_r = float(r_w) / float(cameras[vn]["ortho_scale_m"])
            for daz in np.linspace(-24.0, 24.0, 25):
                az_try = nom_az + float(daz)
                cs = dict(cameras[vn])
                cs["azimuth_deg"] = az_try
                cam_try = CameraModel.from_orbit_dict(cs, width=r_w, height=r_h)
                tbuf, _ = rasterize_triangle_id_and_depth(v_posed_bl, tris, cam_try)
                hit = tbuf >= 0
                if not hit.any():
                    continue
                _, xs_h = np.nonzero(hit)
                # Closed-form horizontal centering shift along cam_try.right
                shift_m = (float(xs_h.mean()) - cx_obs) / max(1e-3, ppm_r)
                tgt_try = base_tgt + cam_try.right * shift_m
                cs["target_blender_m"] = tgt_try.tolist()
                cam_c = CameraModel.from_orbit_dict(cs, width=r_w, height=r_h)
                tbuf2, _ = rasterize_triangle_id_and_depth(v_posed_bl, tris, cam_c)
                hit2 = tbuf2 >= 0
                iou = float((hit2 & mo).sum()) / max(1, int((hit2 | mo).sum()))
                if iou > best_iou:
                    best_iou = iou
                    best_az = az_try
                    best_tgt = tgt_try
            cameras[vn]["azimuth_deg"] = round(best_az, 2)
            cameras[vn]["target_blender_m"] = [round(float(x), 5) for x in best_tgt]
    return cameras


def solve_gnm_multires_sculpt(
    subject_id: str,
    view_specs: list[dict[str, Any]],
    *,
    scope: str = "head",              # "head" | "whole_body"
    camera_mode: str = "pinhole",     # "pinhole" | "ortho"
    levels: int = 1,                  # 0 = 31.7k base, 1 = 127k Catmull-Clark, 2 = 508k
    work_res: int = 512,
    glr_preset: str = "vit_large",
    enable_ear_align: bool = True,
    glr_gain: float = 0.014,
    level_options: dict[int, LevelOptions] | None = None,
    normal_blur_sigma: float = 0.75,
    solve_mode: str = "sequential_lock",  # "sequential_lock" (front locks first!) | "joint"
    snapshots_out: list[dict[str, Any]] | None = None,
    stage_a_steps: int = 130,
    allow_frozen_holdout: bool = False,
) -> MultiresSculptResult:
    """Run unified Stage A (GNM parametric) + Stage B (Generic Sparse Multires + People locks)."""
    assert_not_holdout(subject_id, allow_frozen_holdout=allow_frozen_holdout)
    adapter = GNMBodyAdapter(DEFAULT_GNM_BODY_NPZ)

    # Separate body views from optional dedicated close-up head views (`region_mode == "head"`)
    head_specs_extra = (
        [s for s in view_specs if str(s.get("region_mode", "")) == "head"]
        if scope == "whole_body"
        else []
    )
    body_all_specs = (
        [s for s in view_specs if str(s.get("region_mode", "")) != "head"]
        if (scope == "whole_body" and camera_mode == "ortho" and head_specs_extra)
        else view_specs
    )
    # In ortho whole-body mode, fit Stage A identity + pose strictly on the exact orthogonal
    # turntable views (`front`, `profile`, `back`) when available so uncalibrated oblique
    # azimuths (`±33°..±45°`) never pull forearms outward before `_solve_ortho_body_cameras`!
    ortho_core_specs = [
        s for s in body_all_specs if str(s.get("view_kind", "")) in ("front", "profile", "back")
    ]
    body_stage_a_specs = (
        ortho_core_specs
        if (
            scope == "whole_body"
            and camera_mode == "ortho"
            and any(str(s.get("view_kind", "")) == "front" for s in ortho_core_specs)
            and any(str(s.get("view_kind", "")) == "profile" for s in ortho_core_specs)
        )
        else body_all_specs
    )

    # -----------------------------------------------------------------------
    # Stage A: Parametric GNM Body v4 identity + A-pose + camera initialization
    # -----------------------------------------------------------------------
    if camera_mode == "ortho" and scope == "head":
        # For calibrated orthographic turntable scans (like Mara `sources/mara/scan/`),
        # run parametric GNM Stage A using a long-telephoto (400mm) approximation for
        # identity fitting, then lock exact shared orthographic cameras!
        tele_specs = []
        for s in view_specs:
            s2 = dict(s)
            if not s2.get("known_camera"):
                s2.setdefault("focal_mm", 350.0)
                s2.setdefault("initial_distance_m", 3.2)
            tele_specs.append(s2)
        stage_a_cfg = SculptConfig(
            work_res=min(384, work_res),
            stage_a_steps=stage_a_steps,
            stage_b1_front_steps=0,
            stage_b2_profile_steps=0,
            stage_b3_oblique_steps=0,
            fit_pose_alignment=False,
            enable_fine_brush=False,
            glr_preset=glr_preset,
        )
        stage_a_res = fit_whole_body_and_head_sculpt(
            subject_id, tele_specs, config=stage_a_cfg, allow_frozen_holdout=allow_frozen_holdout
        )
        v_param_yup = stage_a_res.neutral_parametric_vertices.copy()
        sub = extract_gnm_skin_submesh(adapter, v_param_yup)
        cameras, glr_map = _solve_ortho_head_cameras(
            adapter, gnm_yup_to_blender_zup_np(v_param_yup), sub.quads, view_specs, work_res=work_res, glr_preset=glr_preset
        )
        cameras = _refine_ortho_profile_target_y(sub.verts_bl, sub.quads, cameras, view_specs, work_res=work_res)
    else:
        run_specs = []
        for s in body_stage_a_specs:
            s2 = dict(s)
            if camera_mode == "ortho" and not s2.get("known_camera"):
                s2.setdefault("focal_mm", 350.0)
                s2.setdefault("initial_distance_m", 10.5)
            run_specs.append(s2)
        stage_a_cfg = SculptConfig(
            work_res=min(384, work_res),
            stage_a_steps=stage_a_steps,
            stage_b1_front_steps=0,
            stage_b2_profile_steps=0,
            stage_b3_oblique_steps=0,
            fit_pose_alignment=(scope == "whole_body"),
            enable_fine_brush=False,
            glr_preset=glr_preset,
        )
        stage_a_res = fit_whole_body_and_head_sculpt(
            subject_id, run_specs, config=stage_a_cfg, allow_frozen_holdout=allow_frozen_holdout
        )
        v_param_yup = stage_a_res.neutral_parametric_vertices.copy()
        sub = extract_gnm_skin_submesh(adapter, v_param_yup)
        cameras = {}
        for s in body_stage_a_specs:
            vn = str(s["view_name"])
            if s.get("known_camera"):
                cameras[vn] = dict(s["known_camera"])
            else:
                cameras[vn] = dict(stage_a_res.cameras[vn])
        glr_slots, body_lidx = _build_glr_to_body_index_map(adapter, glr_preset)
        glr_map = {"glr_slots": glr_slots, "body_lidx": body_lidx}

    # If whole_body has a non-zero A-pose alignment between neutral and reference photos,
    # evaluate the Stage A posed mesh so all multi-view sensors match the reference pose!
    # Then transfer the sculpted neutral delta cleanly back to neutral space.
    pose_rotvecs = dict(stage_a_res.pose_rotvecs)
    if camera_mode == "ortho" and scope == "whole_body":
        # Calibrated orthographic turnarounds are upright & level; keep limb A-pose alignment
        # while preventing spurious head/neck/spine twists from sparse full-body landmarks.
        for k_up in ("head", "neck", "spine_1"):
            pose_rotvecs.pop(k_up, None)
    diff_body = DifferentiableGNMBody(adapter)
    with torch.no_grad():
        rt_vec = pose_rotvecs.get("root_translation")
        root_trans_t = (
            torch.tensor(rt_vec, dtype=torch.float32) if rt_vec is not None else torch.zeros(3, dtype=torch.float32)
        )
        sym_params = {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in pose_rotvecs.items()
            if k != "root_translation"
        }
        rv_t = (
            _symmetric_pose_rotvecs(diff_body, sym_params)
            if sym_params
            else torch.zeros((diff_body.num_joints, 3), dtype=torch.float32)
        )
        has_pose = bool(
            float(torch.linalg.norm(rv_t).item()) > 1e-5
            or float(torch.linalg.norm(root_trans_t).item()) > 1e-5
        )
        if has_pose:
            v_t = torch.tensor(v_param_yup, dtype=torch.float32)
            j_t = torch.tensor(stage_a_res.neutral_joints_64, dtype=torch.float32)
            v_solve_init_yup = (
                diff_body.pose_lbs(v_t, j_t, rv_t, root_translation=root_trans_t).cpu().numpy().astype(np.float64)
            )
            # Compute per-joint world rotations via FK for pulling sculpted delta back to neutral rest pose
            r_local = rodrigues_batch(rv_t)
            world_r: list[torch.Tensor | None] = [None] * diff_body.num_joints
            for j in diff_body.fk_order:
                p = diff_body.parents[j]
                world_r[j] = r_local[j] if p < 0 else (world_r[p] @ r_local[j])
            r_j = torch.stack([r for r in world_r if r is not None], dim=0)  # (64, 3, 3)
            r_blend = torch.einsum("nj,jkl->nkl", diff_body.weights_64, r_j).cpu().numpy()
            # Closest proper rotation via SVD for lossless inverse mapping
            u_svd, _, vt_svd = np.linalg.svd(r_blend)
            u_svd[:, :, -1] *= np.sign(np.linalg.det(u_svd @ vt_svd))[:, None]
            r_skin_yup = u_svd @ vt_svd  # (37105, 3, 3)
        else:
            v_solve_init_yup = v_param_yup.copy()
            r_skin_yup = None

    sub = extract_gnm_skin_submesh(adapter, v_solve_init_yup)

    # Relax sharp linear-blend-skinning (LBS) elbow-crook pinch on strongly bent-elbow poses
    # using volume-preserving Taubin smoothing strictly localized to the arm/elbow blend zone!
    if has_pose and scope == "whole_body":
        elb_rv = pose_rotvecs.get("elbow")
        if elb_rv is not None and float(np.linalg.norm(elb_rv)) > 0.35:
            u_ids = [i for i, jn in enumerate(adapter.deform_joint_names) if jn.endswith("_arm")]
            e_ids = [i for i, jn in enumerate(adapter.deform_joint_names) if "_elbow" in jn or "_forearm" in jn]
            if u_ids and e_ids:
                wu = adapter.deform_weights_88[sub.skin_vidx][:, u_ids].sum(axis=1).astype(np.float64)
                we = adapter.deform_weights_88[sub.skin_vidx][:, e_ids].sum(axis=1).astype(np.float64)
                w_crease = smooth_ramp(0.04, 0.22, 4.0 * wu * we)
                if float(w_crease.max()) > 0.1:
                    from .sparse_multires import edge_incidence
                    _, _, D_e = edge_incidence(sub.quads, len(sub.verts_bl))
                    A_e = (D_e.T @ D_e).tocsr()
                    deg = np.maximum(1.0, A_e.diagonal().astype(np.float64))
                    # Uniform neighbor average operator: avg(v) = v - (L @ v) / deg
                    v_s = sub.verts_bl.copy()
                    for _ in range(18):
                        lap1 = (A_e @ v_s) / deg[:, None]
                        v_s = v_s - (0.48 * w_crease)[:, None] * lap1
                        lap2 = (A_e @ v_s) / deg[:, None]
                        v_s = v_s + (0.50 * w_crease)[:, None] * lap2
                    sub.verts_bl = v_s
                    v_solve_init_yup[sub.skin_vidx] = blender_zup_to_gnm_yup_np(v_s)

    if camera_mode == "ortho" and scope == "whole_body":
        cameras = _solve_ortho_body_cameras(sub.verts_bl, sub.quads, body_all_specs, work_res=work_res)
        if head_specs_extra:
            head_cams, glr_map = _solve_ortho_head_cameras(
                adapter,
                gnm_yup_to_blender_zup_np(v_solve_init_yup),
                sub.quads,
                head_specs_extra,
                work_res=min(512, work_res),
                glr_preset=glr_preset,
            )
            head_cams = _refine_ortho_profile_target_y(
                sub.verts_bl, sub.quads, head_cams, head_specs_extra, work_res=min(512, work_res)
            )
            cameras.update(head_cams)

    # Precompute anatomical region masks for clean whole-body + head / arm-occluded-profile fusion
    z_skin_max = float(sub.verts_bl[:, 2].max())
    z_skin_min = float(sub.verts_bl[:, 2].min())
    body_h = max(0.3, z_skin_max - z_skin_min)
    head_cut_z_bl = z_skin_max - 0.255
    head_ramp = smooth_ramp(head_cut_z_bl - 0.045, head_cut_z_bl + 0.015, sub.verts_bl[:, 2])
    arm_joint_ids = [
        i
        for i, jn in enumerate(adapter.deform_joint_names)
        if any(k in jn for k in ("_arm", "_elbow", "_hand"))
    ]
    arm_w_full = adapter.deform_weights_88[:, arm_joint_ids].sum(axis=1) if arm_joint_ids else np.zeros(len(v_solve_init_yup))
    arm_w_skin = np.clip(arm_w_full[sub.skin_vidx].astype(np.float64), 0.0, 1.0)
    arm_exclude_raster = arm_w_skin > 0.62
    skin_tris_0 = quads_to_triangles(sub.quads)
    arm_tris_only = skin_tris_0[np.any(arm_w_skin[skin_tris_0] > 0.25, axis=1)]
    # Smooth featureless upper bald forehead mask (above brow arch): prevents monocular Lotus-Normal
    # bas-relief bias on front.png from flattening the upper skull dome in West/East profile views!
    forehead_g = np.clip(sub.groups.get("forehead_region", np.zeros(len(sub.verts_bl))), 0.0, 1.0)
    brow_g = np.maximum(
        sub.groups.get("left_brow_region", np.zeros(len(sub.verts_bl))),
        sub.groups.get("right_brow_region", np.zeros(len(sub.verts_bl))),
    )
    if np.any(brow_g > 0.5):
        z_brow_top = float(np.percentile(sub.verts_bl[brow_g > 0.5, 2], 90))
        upper_bald_dome = smooth_ramp(z_brow_top + 0.014, z_brow_top + 0.042, sub.verts_bl[:, 2]) * smooth_ramp(0.2, 0.8, forehead_g + (sub.verts_bl[:, 2] > z_brow_top + 0.032).astype(np.float64))
    else:
        upper_bald_dome = np.zeros(len(sub.verts_bl), dtype=np.float64)
    # Lateral torso flank band covered by hanging arms in side-profile turnarounds
    skin_vn0 = compute_vertex_normals(sub.verts_bl, sub.quads)
    z_frac = (sub.verts_bl[:, 2] - z_skin_min) / body_h
    y_rel = sub.verts_bl[:, 1] - float(np.median(sub.verts_bl[:, 1]))
    flank_under_arm = (
        smooth_ramp(0.38, 0.45, z_frac)
        * smooth_ramp(0.76, 0.68, z_frac)
        * smooth_ramp(0.45, 0.75, np.abs(skin_vn0[:, 0]))
        * smooth_ramp(0.085, 0.045, np.abs(y_rel))
    )
    has_dedicated_head_views = bool(head_specs_extra)

    # -----------------------------------------------------------------------
    # Build calibrated ViewSensors (with auto normal-map axis sign verification!)
    # -----------------------------------------------------------------------
    sensors: list[ViewSensor] = []
    primary_sensors: list[ViewSensor] = []
    profile_list_sensors: list[ViewSensor] = []
    rear_list_sensors: list[ViewSensor] = []
    oblique_list_sensors: list[ViewSensor] = []
    profile_sensors: dict[str, ViewSensor] = {}
    glr_obs: list[dict[str, Any]] = []
    glr_slots = glr_map["glr_slots"]
    body_lidx = glr_map["body_lidx"]
    skin_lidx = sub.full_to_skin[body_lidx]
    valid_lm = skin_lidx >= 0
    glr_slots = glr_slots[valid_lm]
    skin_lidx = skin_lidx[valid_lm]

    for spec in view_specs:
        vname = str(spec["view_name"])
        vkind = str(spec.get("view_kind", "front"))
        rmode = str(spec.get("region_mode", "head" if scope == "head" else "full"))
        if bool(spec.get("holdout", False)):
            continue
        cam_spec = cameras[vname]
        img_pil = Image.open(spec["image_path"])
        raw = np.asarray(img_pil, dtype=np.uint8)
        rgb_full = np.asarray(img_pil.convert("RGB"), dtype=np.uint8)
        exp_mask = (
            np.asarray(Image.open(spec["mask_path"]).convert("L"), dtype=np.uint8)
            if spec.get("mask_path") and Path(spec["mask_path"]).is_file()
            else None
        )
        mask_full = extract_foreground_mask(raw, explicit_mask=exp_mask)

        rh, rw = rgb_full.shape[:2]
        eff_res = min(512, work_res) if (scope == "whole_body" and rmode == "head") else work_res
        sc = eff_res / float(max(rh, rw))
        w = max(128, int(round(rw * sc)))
        h = max(128, int(round(rh * sc)))
        rgb = cv2.resize(rgb_full, (w, h), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask_full.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
        cam = CameraModel.from_orbit_dict(cam_spec, width=w, height=h)
        bottom_crop_y = int(round(h * float(spec.get("bottom_crop_frac", 0.82 if rmode == "head" else 1.0))))

        n_cam = None
        if spec.get("normal_path") and Path(spec["normal_path"]).is_file():
            n_rgb = np.asarray(Image.open(spec["normal_path"]).convert("RGB"), dtype=np.uint8)
            n_rgb = cv2.resize(n_rgb, (w, h), interpolation=cv2.INTER_AREA)
            n_dec = decode_normal_map(n_rgb, blur_sigma=float(normal_blur_sigma))
            n_cam, signs, sign_sc = auto_orient_normal_map(n_dec, sub.verts_bl, sub.quads, cam, mask)
            cameras[vname]["normal_sign"] = [float(signs[0]), float(signs[1]), round(sign_sc, 3)]

        d_near = None
        if spec.get("depth_path") and Path(spec["depth_path"]).is_file():
            d_rgb = np.asarray(Image.open(spec["depth_path"]).convert("RGB"), dtype=np.uint8)
            d_rgb = cv2.resize(d_rgb, (w, h), interpolation=cv2.INTER_AREA)
            d_near, _ = decode_depth_map(d_rgb, blur_sigma=0.65)

        v_w = float(spec.get("view_weight", 1.35 if vkind == "front" else 1.0))

        # Per-sensor anatomical vertex routing (seamless head/body blend + automatic arm-shadow exclusion on side profiles!)
        sensor_vmask: np.ndarray | None = None
        sensor_ex_raster: np.ndarray | None = None
        sensor_ex_img: np.ndarray | None = None
        if scope == "whole_body":
            vm = np.ones(len(sub.verts_bl), dtype=np.float64)
            if has_dedicated_head_views:
                vm *= head_ramp if rmode == "head" else (1.0 - head_ramp)
            if rmode != "head" and vkind == "front" and solve_mode != "dec18_multiview":
                # Keep upper bald forehead dome faithful to true 3D roundness (avoid monocular bas-relief flattening)
                vm *= 1.0 - 0.85 * upper_bald_dome
            if rmode != "head" and vkind == "profile":
                # Edge-on side profiles (`±90°`) ALWAYS overlap raised or hanging arms across the deltoids,
                # upper arms, and upper torso. Exclude arm vertices from side-profile stamping (arms are cleanly
                # observed by 6 unobstructed front/oblique/back views!) AND dilate the 3D arm projection by
                # ~22 mm in screen space so misaligned arm/elbow/hand borders NEVER carve craters into the back!
                vm *= 1.0 - smooth_ramp(0.08, 0.45, arm_w_skin)
                if bool(spec.get("profile_arm_occluded", False)):
                    vm *= 1.0 - 0.90 * flank_under_arm
                    sensor_ex_raster = arm_exclude_raster
                if len(arm_tris_only) > 0:
                    arm_tb, _ = rasterize_triangle_id_and_depth(sub.verts_bl, arm_tris_only, cam)
                    arm_px = (arm_tb >= 0).astype(np.uint8)
                    rad_px = max(7, int(round(0.024 * (cam.px_per_m_ortho if cam.camera_mode == "ortho" else 600.0))))
                    k_sz = 2 * rad_px + 1
                    arm_dil = cv2.dilate(arm_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)))
                    sensor_ex_img = cv2.GaussianBlur(arm_dil.astype(np.float32), (0, 0), max(3.0, rad_px * 0.35))
                    sensor_ex_img = np.clip(sensor_ex_img * 1.4, 0.0, 1.0).astype(np.float64)
            sensor_vmask = vm

        sensor = ViewSensor(
            vname,
            cam,
            mask,
            normal_cam=n_cam,
            depth_near=d_near,
            exclude_mask=sensor_ex_img,
            bottom_crop_y=bottom_crop_y,
            view_weight=v_w,
            z_tol_m=0.0032 if rmode == "head" else 0.0065,
            vertex_mask=sensor_vmask,
            exclude_raster_verts=sensor_ex_raster,
        )
        sensors.append(sensor)
        if vkind == "front":
            primary_sensors.append(sensor)
        elif vkind == "back":
            rear_list_sensors.append(sensor)
        elif vkind == "oblique" and scope == "whole_body":
            oblique_list_sensors.append(sensor)
        else:
            profile_list_sensors.append(sensor)

        if vkind == "profile" and (scope == "head" or rmode == "head" or solve_mode == "dec18_multiview"):
            az = float(cam_spec.get("azimuth_deg", 0.0))
            if az > 45.0:
                profile_sensors["left"] = sensor
            elif az < -45.0:
                profile_sensors["right"] = sensor

        if glr_gain > 0.0 and vkind in ("front", "oblique"):
            if scope == "head" or rmode == "head":
                coords, sigmas, _ = detect_glr_landmarks(rgb, preset=glr_preset)
                if coords is not None:
                    glr_obs.append(
                        {
                            "view_name": vname,
                            "cam": cam,
                            "skin_lidx": skin_lidx,
                            "lm_uv": coords[glr_slots].astype(np.float64),
                            "lm_w": np.clip(1.0 / np.maximum(sigmas[glr_slots].astype(np.float64), 1.5), 0.05, 0.70),
                        }
                    )
            elif vkind == "front" and not has_dedicated_head_views:
                # Cropped-head GLR landmark lock directly from full-res full-body front photo!
                ys_f, xs_f = np.nonzero(mask_full)
                if len(xs_f) > 200:
                    fy0, fy1 = int(ys_f.min()), int(ys_f.max())
                    fx0, fx1 = int(xs_f.min()), int(xs_f.max())
                    fbh = max(1, fy1 - fy0)
                    fcx = 0.5 * (fx0 + fx1)
                    cy0 = max(0, int(round(fy0 - 0.03 * fbh)))
                    cy1 = min(rgb_full.shape[0], int(round(fy0 + 0.22 * fbh)))
                    hw_c = int(round(0.14 * fbh))
                    cx0 = max(0, int(round(fcx - hw_c)))
                    cx1 = min(rgb_full.shape[1], int(round(fcx + hw_c)))
                    if (cy1 - cy0) >= 64 and (cx1 - cx0) >= 64:
                        head_crop = rgb_full[cy0:cy1, cx0:cx1]
                        coords, sigmas, _ = detect_glr_landmarks(head_crop, preset=glr_preset)
                        if coords is not None:
                            sx_to_w = float(w) / float(rgb_full.shape[1])
                            sy_to_h = float(h) / float(rgb_full.shape[0])
                            c_mapped = coords[glr_slots].astype(np.float64)
                            c_mapped[:, 0] = (c_mapped[:, 0] + cx0) * sx_to_w
                            c_mapped[:, 1] = (c_mapped[:, 1] + cy0) * sy_to_h
                            sig_scaled = sigmas[glr_slots].astype(np.float64) * sx_to_w
                            sig_raw = sigmas[glr_slots].astype(np.float64)
                            # Keep ONLY high-confidence facial landmarks (eyes, brows, nose, lips, jaw, ears).
                            # On bald/shaved heads, uncertain hairline/scalp/neck landmarks (sigma_raw > 3.5 px
                            # or upper forehead_region) drift onto the top skull silhouette and would drag the
                            # anterior forehead vertically into a flat wall if anchored!
                            forehead_g = sub.groups.get("forehead_region", np.zeros(len(sub.verts_bl)))
                            is_scalp_or_uncertain = (sig_raw > 3.5) | (forehead_g[skin_lidx] > 0.5)
                            w_clean = np.where(
                                is_scalp_or_uncertain,
                                0.0,
                                np.clip(1.0 / np.maximum(sig_scaled, 1.0), 0.10, 0.70),
                            )
                            glr_obs.append(
                                {
                                    "view_name": vname,
                                    "cam": cam,
                                    "skin_lidx": skin_lidx,
                                    "lm_uv": c_mapped,
                                    "lm_w": w_clean,
                                }
                            )

    # -----------------------------------------------------------------------
    # Stage B0: People Pre-Locks — Elastic Profile Ear Alignment & Eyelid Aperture Fit
    # -----------------------------------------------------------------------
    v_skin_start = sub.verts_bl.copy()
    if enable_ear_align and profile_sensors and (scope == "head" or has_dedicated_head_views) and solve_mode != "dec18_multiview":
        v_skin_start, ear_info = align_profile_ears(v_skin_start, sub.quads, sub.groups, profile_sensors)
    else:
        ear_info = {"applied": False}

    # Fit neutral eyelid aperture along GNM's anatomical OpenXR eyelid-sliding manifold
    # (Skip pre-alignment eyelid sliding in sequential_lock/dec18_multiview whole-body ortho mode where
    #  in-plane GLR orbital anchors align the entire eye/lid contour jointly before stamping.)
    eyelid_info: dict[str, Any] = {"applied": False}
    front_glr = [g for g in glr_obs if g["view_name"] in ("face", "front", "head_front", "head_face")]
    use_inplane_glr = bool(front_glr and solve_mode in ("sequential_lock", "dec18_multiview") and primary_sensors)
    if front_glr and not use_inplane_glr:
        fg = front_glr[0]
        v_skin_start, eyelid_info = fit_gnm_eyelid_aperture(
            adapter,
            sub.skin_vidx,
            v_skin_start,
            sub.groups,
            fg["cam"],
            fg["skin_lidx"],
            fg["lm_uv"],
            fg["lm_w"],
        )

    # -----------------------------------------------------------------------
    # Stage B1..BL: Generic Multi-Level Sparse Normal-Offset Backbone
    # -----------------------------------------------------------------------
    head_cut_z = float(v_skin_start[:, 2].max()) - 0.265 if scope == "head" else None
    freedom = compute_people_freedom_mask(v_skin_start, sub.groups, scope=scope, head_cut_z=head_cut_z)
    # Keep open fingers/hands gliding smoothly as a unit during in-plane alignment (prevents thin finger-web folds!)
    hand_m_ip = np.zeros(len(v_skin_start), dtype=np.float64)
    for k_h in ("left_hand", "right_hand"):
        if k_h in sub.groups:
            hand_m_ip = np.maximum(hand_m_ip, sub.groups[k_h])
    inplane_freedom = freedom * (1.0 - 0.85 * smooth_ramp(0.25, 0.85, hand_m_ip)) if scope == "whole_body" else freedom
    # Keep armpit freely sculptable during Front Lock; cavities (`mouth_sock` and non-exterior
    # nostrils/eye-sockets) receive `observe_mask = 0` so exterior-guided carrier normals carry
    # them smoothly with ZERO 1-edge freeze cliff on the lip slit or nostril rims!
    mouth_sock = np.clip(sub.groups.get("mouth_sock", np.zeros(len(v_skin_start), dtype=np.float64)), 0.0, 1.0)
    skin_ext = np.clip(sub.groups.get("skin_exterior", np.ones(len(v_skin_start), dtype=np.float64)), 0.0, 1.0)
    observe_mask = np.clip(skin_ext * (1.0 - mouth_sock), 0.0, 1.0)
    cavity_mask = ((mouth_sock > 0.5) | (skin_ext < 0.5)).astype(np.float64)
    front_inplane_anchors = (
        [(fg["skin_lidx"], fg["lm_uv"], fg["lm_w"]) for fg in front_glr[:1]]
        if use_inplane_glr
        else None
    )

    def _people_extra_constraints(lvl: int, cur_v: np.ndarray, n0: np.ndarray, _q: np.ndarray):
        if glr_gain <= 0.0 or not glr_obs:
            return None
        # Taper GLR anchor gain across levels so Level 1/2 relief is driven purely by crisp normals
        g_lvl = glr_gain / (1.0 + 1.5 * lvl)
        return build_glr_1dof_terms(glr_obs, cur_v, n0, gain=g_lvl)

    if solve_mode == "dec18_multiview" and primary_sensors:
        # Build clean volume-stage sensors (outer silhouettes active across full body, relying on
        # `not_occluded` z-buffer checks for internal arm-over-torso overlaps) and refresh the
        # dilated 3D arm-shadow masks on `west`/`east` AFTER Stage 1+2 before FEM normal relief!
        sensors_vol: list[ViewSensor] = []
        for s in sensors:
            sensors_vol.append(
                ViewSensor(
                    s.name,
                    s.cam,
                    s.mask,
                    normal_cam=s.normal_cam,
                    depth_near=s.depth_near,
                    exclude_mask=None,
                    bottom_crop_y=s.bottom_crop_y,
                    view_weight=s.view_weight,
                    z_tol_m=s.z_tol_m,
                    vertex_mask=None,
                    exclude_raster_verts=None,
                )
            )

        def _ear_stage(v_cur_0: np.ndarray, q_0: np.ndarray):
            if enable_ear_align and profile_sensors:
                return align_profile_ears(v_cur_0, q_0, sub.groups, profile_sensors)
            return v_cur_0.copy(), {"applied": False}

        def _refresh_arm_shadows(v_cur_0: np.ndarray, q_0: np.ndarray, s_list: list[ViewSensor]) -> list[ViewSensor]:
            if scope != "whole_body" or len(arm_tris_only) == 0:
                return s_list
            refreshed: list[ViewSensor] = []
            for s in s_list:
                if float(s.exclude.max()) > 1e-4:
                    arm_tb, _ = rasterize_triangle_id_and_depth(v_cur_0, arm_tris_only, s.cam)
                    arm_px = (arm_tb >= 0).astype(np.uint8)
                    rad_px = max(7, int(round(0.024 * (s.cam.px_per_m_ortho if s.cam.camera_mode == "ortho" else 600.0))))
                    k_sz = 2 * rad_px + 1
                    arm_dil = cv2.dilate(arm_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)))
                    ex_new = cv2.GaussianBlur(arm_dil.astype(np.float32), (0, 0), max(3.0, rad_px * 0.35))
                    ex_new = np.clip(ex_new * 1.4, 0.0, 1.0).astype(np.float64)
                    refreshed.append(
                        ViewSensor(
                            s.name,
                            s.cam,
                            s.mask,
                            normal_cam=s.normal_cam,
                            depth_near=s.depth_near,
                            exclude_mask=ex_new,
                            bottom_crop_y=s.bottom_crop_y,
                            view_weight=s.view_weight,
                            z_tol_m=s.z_tol_m,
                            vertex_mask=s.vertex_mask,
                            exclude_raster_verts=s.exclude_raster_verts,
                        )
                    )
                else:
                    refreshed.append(s)
            return refreshed

        lvl_results, lock_audit = run_dec18_multiview_shell_sculpt(
            v_skin_start,
            sub.quads,
            sensors,
            front_sensor=primary_sensors[0],
            sensors_volume=sensors_vol,
            front_anchors=front_inplane_anchors,
            freedom_0=freedom,
            volume_freedom_0=inplane_freedom,
            cavity_mask_0=cavity_mask,
            ear_align_fn=_ear_stage,
            refresh_sensors_fn=_refresh_arm_shadows,
            levels=levels,
            snapshots_out=snapshots_out,
        )
        ear_info = lock_audit.get("ear_alignment", ear_info)
    elif solve_mode == "sequential_lock" and primary_sensors:
        lvl_results, lock_audit = run_sequential_perspective_lock_sculpt(
            v_skin_start,
            sub.quads,
            primary_sensors,
            profile_list_sensors,
            rear_list_sensors,
            oblique_sensors=oblique_list_sensors,
            freedom=freedom,
            inplane_freedom=inplane_freedom,
            observe_mask=observe_mask,
            cavity_mask=cavity_mask,
            front_inplane_anchors=front_inplane_anchors,
            levels=levels,
            level_options=level_options,
            # When `front_inplane_anchors` aligns all 534 GLR facial landmarks in-plane to < 0.4 mm,
            # omit redundant 1-DOF normal-axis GLR pulls so Phase 1B normal stamping stays silky smooth!
            extra_constraints_fn=(None if use_inplane_glr else (_people_extra_constraints if glr_obs else None)),
            snapshots_out=snapshots_out,
        )
    else:
        lvl_results = run_progressive_multires_sculpt(
            v_skin_start,
            sub.quads,
            sensors,
            freedom=freedom,
            observe_mask=observe_mask,
            cavity_mask=cavity_mask,
            levels=levels,
            level_options=level_options,
            extra_constraints_fn=_people_extra_constraints if glr_obs else None,
            snapshots_out=snapshots_out,
        )
        lock_audit = {"mode": "joint"}

    # Reconstruct full 37,105-vert Level-0 posed mesh + enforce eyeball clearance + rigid interior parts
    from .sparse_multires import catmull_clark_operator

    v_full_posed_yup = v_solve_init_yup.copy()
    v_full_posed_yup[sub.skin_vidx] = blender_zup_to_gnm_yup_np(lvl_results[0].vertices)
    v_full_posed_yup = rigid_reattach_interior_parts(adapter, v_solve_init_yup, v_full_posed_yup)

    pushed_map: dict[str, int] = {}
    ext_lvl = sub.groups.get("skin_exterior", np.ones(len(sub.verts_bl), dtype=np.float64)).copy()
    q_cur = sub.quads
    for res in lvl_results:
        if res.level > 0:
            op_ext, q_cur = catmull_clark_operator(len(ext_lvl), q_cur, smooth=False)
            ext_lvl = op_ext @ ext_lvl
        v_clamped, n_push = enforce_eyeball_clearance(
            res.vertices, sub.groups, v_full_posed_yup, adapter, skin_exterior_mask=ext_lvl
        )
        res.vertices = v_clamped
        pushed_map[f"level{res.level}"] = n_push

    # Refresh Level-0 full array after eyeball clearance & map back to neutral rest space if posed
    v_full_posed_yup[sub.skin_vidx] = blender_zup_to_gnm_yup_np(lvl_results[0].vertices)
    if has_pose and r_skin_yup is not None:
        delta_posed = v_full_posed_yup - v_solve_init_yup
        delta_neutral = np.einsum("nji,nj->ni", r_skin_yup, delta_posed)
        v_level0_neutral_yup = v_param_yup + delta_neutral
        v_level0_neutral_yup = rigid_reattach_interior_parts(adapter, v_param_yup, v_level0_neutral_yup)
    else:
        v_level0_neutral_yup = v_full_posed_yup.copy()

    # Geometric health gate on Level-0 skin mesh vs parametric GNM
    skin_tris = quads_to_triangles(sub.quads)
    gate_report = evaluate_deformation_gate(
        v_param_yup[sub.skin_vidx],
        v_level0_neutral_yup[sub.skin_vidx],
        skin_tris,
        region="face" if scope == "head" else "body",
        stage="sculpt_l0",
    )
    gate = asdict(gate_report)
    gate["reasons"] = list(gate_report.reasons)

    return MultiresSculptResult(
        subject_id=subject_id,
        scope=scope,
        levels=levels,
        body_identity=stage_a_res.body_identity,
        parametric_full_yup=v_param_yup,
        level0_full_yup=v_level0_neutral_yup,
        level0_posed_yup=v_full_posed_yup,
        level_results=lvl_results,
        cameras=cameras,
        ear_alignment=ear_info,
        eyelid_aperture=eyelid_info,
        eyeball_clearance_pushed=pushed_map,
        deformation_gate=gate,
        pose_rotvecs=pose_rotvecs,
        lock_audit=lock_audit,
    )
