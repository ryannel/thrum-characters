"""Unified empirical sculpt audit, native zoomed-camera microscope, and sub-step forensics CLI.

Runs a single deterministic, offline pass over a sculpt GLB and its calibrated views:
  1. Mesh integrity (watertight, degenerate tris, self-contacts) & regional Nyquist spacing
     (explicitly checking Head/Face and Hands so coarse meshes fail before fitting).
  2. Locked-view drift & non-regression check against an earlier stage GLB.
  3. Native zoomed-camera microscopy (`~0.25-0.45 mm/px`, 320x320 per region, triangle-culled
     to each crop) across ALL high-risk regions: Full Face, Lips/Chin/Throat, Left & Right Ears,
     Left & Right Armpits, Forearm Rim, Left & Right Hands, Crotch/Pelvis, and Feet/Toes.
     Measures regional normal error, abrupt flat/smooth turns, high-frequency corduroy/striping
     excess (`hf_excess_deg`, `hf_ripple_pct` catching marching-cubes stairsteps and crinkled
     surfaces), silhouette rim error, and depth-layer occlusion edges, and writes a labeled
     microscope sheet (`audit_regions_zoom.png`).
  4. 360-degree surface damage, spatially blind 25mm worst-patch, rim-sawtooth, and mask-webbing
     audit (`audit_360_surface_damage`), plus `audit_hotspots.png`.
  5. Optional sub-step patch attribution (`--trace-steps` / `--trace-dir`) tracing the top
     failing regions at native zoomed resolution across solver sub-steps (`audit_substep_trace.png`).

Exit codes:
  0 = All empirical gates passed (or `--no-gate` was requested).
  2 = One or more empirical gates failed.
  1 = Invalid arguments or missing inputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "pipeline") not in sys.path:
    sys.path.insert(0, str(ROOT / "pipeline"))

from thrum_pipeline.sculpt.normal_depth import decode_normal_map
from thrum_pipeline.sculpt.people_locks import auto_orient_normal_map, gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    compute_vertex_normals,
    rasterize_triangle_id_and_depth,
    unit_vectors,
)
from thrum_pipeline.verify.sculpt_fidelity.body_diagnostics import audit_360_surface_damage


DEFAULT_THRESHOLDS: dict[str, Any] = {
    "require_watertight": True,
    "max_self_contacts": 0,
    "max_degenerate_tris": 0,
    "max_head_edge_mm": 1.35,
    "max_hand_edge_mm": 1.35,
    "max_body_edge_mm": 3.8,
    "max_locked_vertex_p99_mm": 0.05,
    "max_locked_normal_p95_deg": 0.25,
    "max_locked_depth_p95_mm": 0.20,
    "max_front_interior_med_deg": 5.0,
    "max_other_interior_med_deg": 9.0,
    "max_front_patch_deg": 7.5,
    "max_other_patch_deg": 12.5,
    "max_view_gouge_pct": 1.8,
    "max_rim_sawtooth_pct": 4.0,
    "max_region_med_deg_front": 6.5,
    "max_region_p95_deg_front": 22.0,
    "max_region_med_deg_other": 11.5,
    "max_region_p95_deg_other": 32.0,
    "max_region_abrupt_smooth_gt15_pct": 1.5,
    "max_region_abrupt_flat_gt20_pct": 2.5,
    "max_region_hf_excess_deg": 1.5,
    "max_region_hf_ripple_pct": 3.0,
    "min_region_iou_front": 0.90,
    "max_layer_edge_bad_pct": 12.0,
}


def _load_visible_clay_scene(glb_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load all visible bare-clay meshes (`Body` + `EyeLeft`/`EyeRight`/`LidMargin*`) as one Blender Z-up mesh."""
    loaded = trimesh.load(str(glb_path), force=None)
    if not isinstance(loaded, trimesh.Scene):
        v_bl = gnm_yup_to_blender_zup_np(np.asarray(loaded.vertices, dtype=np.float64))
        return v_bl, np.asarray(loaded.faces, dtype=np.int32)
    visible_names = {"Body", "EyeLeft", "EyeRight", "LidMarginLeft", "LidMarginRight"}
    parts = [g for name, g in loaded.geometry.items() if name in visible_names]
    if not parts:
        parts = [max(loaded.geometry.values(), key=lambda g: len(g.vertices))]
    vs, fs = [], []
    off = 0
    for g in parts:
        vg = gnm_yup_to_blender_zup_np(np.asarray(g.vertices, dtype=np.float64))
        fg = np.asarray(g.faces, dtype=np.int32) + off
        vs.append(vg)
        fs.append(fg)
        off += len(vg)
    return np.vstack(vs), np.vstack(fs)


def _load_primary_mesh(glb_path: Path) -> tuple[np.ndarray, np.ndarray, trimesh.Trimesh]:
    """Load the primary body/head Trimesh and return (verts_blender_zup, faces, mesh)."""
    loaded = trimesh.load(str(glb_path), force=None)
    if isinstance(loaded, trimesh.Scene):
        if "Body" in loaded.geometry:
            mesh = loaded.geometry["Body"]
        else:
            mesh = max(loaded.geometry.values(), key=lambda g: len(g.vertices))
    else:
        mesh = loaded
    v_yup = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    v_bl = gnm_yup_to_blender_zup_np(v_yup)
    return v_bl, faces, mesh


def _compute_face_normals(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (unit_face_normals, triangle_areas_m2)."""
    p0 = verts[faces[:, 0]]
    p1 = verts[faces[:, 1]]
    p2 = verts[faces[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(cr, axis=1)
    areas = 0.5 * norms
    fn = cr / np.maximum(norms[:, None], 1e-12)
    return fn, areas


def _count_self_contacts(verts: np.ndarray, faces: np.ndarray) -> tuple[int | None, str | None]:
    """Count self-contacting triangles at Dec 18 storage_clearance via swept.contacts."""
    try:
        from depth.shell.safety import storage_clearance
        from swept import contacts
    except Exception as exc:
        return None, f"swept.contacts unavailable: {exc}"
    margin = storage_clearance(verts)
    hits = contacts([verts], faces.astype(np.int32), [[0, 0]], margin=margin)[0]
    return int(hits.sum()), None


def audit_mesh_health_and_nyquist(
    glb_path: Path,
    *,
    scope: str = "whole_body",
    check_contacts: bool = True,
    thresholds: dict[str, Any] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Check watertightness, self-contacts, degenerate faces, and regional edge spacing (mm)."""
    v_bl, faces, mesh = _load_primary_mesh(glb_path)
    _, areas = _compute_face_normals(v_bl, faces)
    degenerate_tris = int((areas < 1e-12).sum())
    is_watertight = bool(mesh.is_watertight)
    euler = int(mesh.euler_number)

    self_contacts: int | None = None
    contacts_note: str | None = None
    if check_contacts:
        self_contacts, contacts_note = _count_self_contacts(v_bl, faces)

    edges = np.unique(
        np.sort(
            np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
            axis=1,
        ),
        axis=0,
    )
    el_mm = np.linalg.norm(v_bl[edges[:, 1]] - v_bl[edges[:, 0]], axis=1) * 1000.0
    emid = 0.5 * (v_bl[edges[:, 0]] + v_bl[edges[:, 1]])
    z_min, z_max = float(v_bl[:, 2].min()), float(v_bl[:, 2].max())
    bh = max(0.15, z_max - z_min)
    zf = (emid[:, 2] - z_min) / bh
    x_abs = np.abs(emid[:, 0])
    x_max = float(np.abs(v_bl[:, 0]).max())

    if scope == "head":
        region_masks = {"head_face": np.ones(len(edges), dtype=bool)}
    else:
        hand_x = max(0.24, 0.72 * x_max)
        is_hand = (zf >= 0.34) & (zf <= 0.86) & (x_abs >= hand_x)
        is_head = zf >= 0.86
        region_masks = {
            "head_face": is_head,
            "hands": is_hand,
            "upper_torso_arms": (zf >= 0.62) & (~is_head) & (~is_hand),
            "mid_torso_pelvis": (zf >= 0.42) & (zf < 0.62) & (~is_hand),
            "legs_feet": zf < 0.42,
        }

    regions: dict[str, dict[str, Any]] = {}
    for rname, rm in region_masks.items():
        if int(rm.sum()) < 10:
            continue
        vals = el_mm[rm]
        regions[rname] = {
            "edge_count": int(rm.sum()),
            "edge_med_mm": round(float(np.median(vals)), 3),
            "edge_p90_mm": round(float(np.percentile(vals, 90)), 3),
            "min_resolvable_feature_mm": round(float(np.median(vals)) * 2.2, 3),
        }

    failed: list[str] = []
    if thresholds.get("require_watertight", True) and not is_watertight:
        failed.append("mesh_not_watertight")
    if degenerate_tris > int(thresholds["max_degenerate_tris"]):
        failed.append(f"degenerate_tris={degenerate_tris} (limit {thresholds['max_degenerate_tris']})")
    if self_contacts is not None and self_contacts > int(thresholds["max_self_contacts"]):
        failed.append(f"self_contacts={self_contacts} (limit {thresholds['max_self_contacts']})")
    if "head_face" in regions and regions["head_face"]["edge_med_mm"] > float(thresholds["max_head_edge_mm"]):
        failed.append(
            f"head_face_edge_med={regions['head_face']['edge_med_mm']}mm "
            f"(limit {thresholds['max_head_edge_mm']}mm)"
        )
    if scope == "whole_body" and "hands" in regions:
        if regions["hands"]["edge_med_mm"] > float(thresholds["max_hand_edge_mm"]):
            failed.append(
                f"hands_edge_med={regions['hands']['edge_med_mm']}mm "
                f"(limit {thresholds['max_hand_edge_mm']}mm)"
            )
    for rname in ("upper_torso_arms", "mid_torso_pelvis", "legs_feet"):
        if rname in regions and regions[rname]["edge_med_mm"] > float(thresholds["max_body_edge_mm"]):
            failed.append(
                f"{rname}_edge_med={regions[rname]['edge_med_mm']}mm "
                f"(limit {thresholds['max_body_edge_mm']}mm)"
            )

    return {
        "passed": len(failed) == 0,
        "failed_checks": failed,
        "vertex_count": int(len(v_bl)),
        "triangle_count": int(len(faces)),
        "height_mm": round(bh * 1000.0, 1),
        "is_watertight": is_watertight,
        "euler_number": euler,
        "degenerate_tris": degenerate_tris,
        "self_contacts": self_contacts,
        "contacts_note": contacts_note,
        "regions": regions,
    }


def _in_mask_neighbor_turn_deg(n_img: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Max 1-pixel neighbor normal turn angle (deg) across strictly in-mask 4-connected edges."""
    out = np.zeros(valid_mask.shape, dtype=np.float32)
    dx_ok = valid_mask[:, 1:] & valid_mask[:, :-1]
    if np.any(dx_ok):
        dot_x = np.clip(np.sum(n_img[:, 1:] * n_img[:, :-1], axis=-1), -1.0, 1.0)
        ang_x = np.where(dx_ok, np.rad2deg(np.arccos(dot_x)), 0.0).astype(np.float32)
        np.maximum(out[:, :-1], ang_x, out=out[:, :-1])
        np.maximum(out[:, 1:], ang_x, out=out[:, 1:])
    dy_ok = valid_mask[1:, :] & valid_mask[:-1, :]
    if np.any(dy_ok):
        dot_y = np.clip(np.sum(n_img[1:, :] * n_img[:-1, :], axis=-1), -1.0, 1.0)
        ang_y = np.where(dy_ok, np.rad2deg(np.arccos(dot_y)), 0.0).astype(np.float32)
        np.maximum(out[:-1, :], ang_y, out=out[:-1, :])
        np.maximum(out[1:, :], ang_y, out=out[1:, :])
    return out


def _high_freq_striping_metrics(
    sn: np.ndarray,
    n_ref: np.ndarray,
    interior: np.ndarray,
    *,
    sigma_px: float = 3.0,
) -> tuple[float, float, np.ndarray]:
    """Measure un-evidenced high-frequency normal striping/corduroy excess in the ~0.5-4mm band.

    Returns `(hf_excess_deg, hf_ripple_pct, ripple_mask)`.
    Uses pixel-wise non-cancelling excess (`max(0, hp_sc - 1.35 * hp_rf)`) normalized strictly
    inside `interior` so crisp reference landmarks never mask corduroy striping on smooth skin.
    """
    m_f = interior.astype(np.float32)
    w_blur = cv2.GaussianBlur(m_f, (0, 0), sigma_px)
    ok = interior & (w_blur > 0.65)
    if int(ok.sum()) < 30:
        return 0.0, 0.0, np.zeros_like(interior)

    def _hp(img: np.ndarray) -> np.ndarray:
        num = cv2.GaussianBlur(np.where(interior[..., None], img, 0.0).astype(np.float32), (0, 0), sigma_px)
        lp = num / np.maximum(w_blur[..., None], 1e-4)
        return np.linalg.norm(img - lp, axis=-1)

    hp_sc = _hp(sn)
    hp_rf = _hp(n_ref)
    # Non-cancelling pixel-wise excess high-frequency energy
    excess_hp = np.maximum(0.0, hp_sc - 1.35 * hp_rf)
    hf_excess_deg = float(np.rad2deg(np.sqrt(np.mean(excess_hp[ok] ** 2))))
    # Per-pixel ripple mask: > ~2.6 deg (0.045 rad) AND > 1.75x reference high-freq energy
    ripple_mask = ok & (hp_sc > np.maximum(0.045, 1.75 * hp_rf))
    hf_ripple_pct = float(ripple_mask[ok].mean() * 100.0)
    return hf_excess_deg, hf_ripple_pct, ripple_mask


def _make_square_box(r0: float, r1: float, c0: float, c1: float, h: int, w: int) -> tuple[int, int, int, int]:
    """Expand shorter axis to a clean square crop clamped within `(h, w)`."""
    cy = 0.5 * (r0 + r1)
    cx = 0.5 * (c0 + c1)
    half = 0.5 * max(r1 - r0, c1 - c0, 24.0)
    half = min(half, 0.5 * min(h, w))
    cy = min(max(cy, half), h - half)
    cx = min(max(cx, half), w - half)
    ir0 = max(0, int(round(cy - half)))
    ir1 = min(h, max(ir0 + 24, int(round(cy + half))))
    ic0 = max(0, int(round(cx - half)))
    ic1 = min(w, max(ic0 + 24, int(round(cx + half))))
    # Force exact square side
    side = min(ir1 - ir0, ic1 - ic0)
    return (ir0, ir0 + side, ic0, ic0 + side)


def _detect_anatomical_boxes(
    mask: np.ndarray,
    *,
    scope: str = "whole_body",
) -> list[tuple[str, str, tuple[int, int, int, int]]]:
    """Locate pose-adaptive square anatomical crop boxes (y0, y1, x0, x1) in native mask coordinates."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        return []
    y0m, y1m = int(ys.min()), int(ys.max())
    hm = max(32, y1m - y0m)
    cx_body = float(np.median(xs))

    if scope == "head":
        return [
            ("full_face", "Full Face", _make_square_box(y0m, y0m + 0.85 * hm, cx_body - 0.42 * hm, cx_body + 0.42 * hm, h, w)),
            ("eyes_nose", "Eyes & Nose", _make_square_box(y0m + 0.28 * hm, y0m + 0.62 * hm, cx_body - 0.30 * hm, cx_body + 0.30 * hm, h, w)),
            ("lips_chin_throat", "Lips / Chin / Throat", _make_square_box(y0m + 0.56 * hm, y0m + 0.96 * hm, cx_body - 0.28 * hm, cx_body + 0.28 * hm, h, w)),
        ]

    head_sel = ys <= (y0m + 0.12 * hm)
    cx_head = float(np.median(xs[head_sel])) if np.any(head_sel) else cx_body
    # Ear x-extents from the ear vertical band (6.5%..11.5% down from crown)
    ear_band = (ys >= y0m + 0.062 * hm) & (ys <= y0m + 0.118 * hm)
    if np.any(ear_band):
        ex_min, ex_max = float(xs[ear_band].min()), float(xs[ear_band].max())
        ey_mid = y0m + 0.090 * hm
    else:
        ex_min, ex_max, ey_mid = cx_head - 0.055 * hm, cx_head + 0.055 * hm, y0m + 0.090 * hm

    def _find_armpit(side: int) -> tuple[float, float]:
        y_lo = int(round(y0m + 0.18 * hm))
        y_hi = int(round(y0m + 0.36 * hm))
        x_mid = int(round(cx_body))
        reach = int(round(0.165 * hm))
        seen_connected = False
        for ry in range(y_lo, min(h, y_hi)):
            row = mask[ry]
            limit = max(0, x_mid - reach) if side < 0 else min(w - 1, x_mid + reach)
            xs_scan = range(x_mid, limit - 1, -1) if side < 0 else range(x_mid, limit + 1, 1)
            in_fg = False
            gap_start: int | None = None
            reentered = False
            fg_span = 0
            for x in xs_scan:
                if row[x]:
                    if not in_fg:
                        in_fg = True
                    elif gap_start is not None:
                        reentered = True
                        break
                    fg_span += 1
                elif in_fg and gap_start is None:
                    gap_start = x
            if not reentered and fg_span >= int(0.11 * hm):
                seen_connected = True
            elif seen_connected and reentered and gap_start is not None and abs(gap_start - x_mid) <= int(0.135 * hm):
                return float(ry), float(gap_start)
        return y0m + 0.255 * hm, cx_body + side * 0.090 * hm

    ap_ly, ap_lx = _find_armpit(-1)
    ap_ry, ap_rx = _find_armpit(+1)

    # Crotch arch detector: scan downward from pelvis (y=0.44..0.60*hm) near cx_body for the first
    # background pixel separating the left and right thighs!
    crotch_y, crotch_x = y0m + 0.515 * hm, cx_body
    for ry in range(int(round(y0m + 0.44 * hm)), min(h, int(round(y0m + 0.60 * hm)))):
        x0_c = max(0, int(round(cx_body - 0.045 * hm)))
        x1_c = min(w, int(round(cx_body + 0.045 * hm)))
        row_c = mask[ry, x0_c:x1_c]
        if row_c.size > 6 and row_c[0] and row_c[-1] and not np.all(row_c):
            bg_idx = np.flatnonzero(~row_c)
            crotch_y = float(ry)
            crotch_x = float(x0_c + np.median(bg_idx))
            break

    # Distal hands detector
    arm_band = (ys >= y0m + 0.12 * hm) & (ys <= y0m + 0.62 * hm)
    ys_a, xs_a = ys[arm_band], xs[arm_band]
    if len(xs_a) >= 40:
        x_min_a, x_max_a = float(xs_a.min()), float(xs_a.max())
        l_sel = xs_a <= (x_min_a + 0.085 * hm)
        r_sel = xs_a >= (x_max_a - 0.085 * hm)
        lh_x = float(np.median(xs_a[l_sel])) if np.any(l_sel) else (cx_body - 0.25 * hm)
        lh_y = float(np.median(ys_a[l_sel])) if np.any(l_sel) else (y0m + 0.45 * hm)
        rh_x = float(np.median(xs_a[r_sel])) if np.any(r_sel) else (cx_body + 0.25 * hm)
        rh_y = float(np.median(ys_a[r_sel])) if np.any(r_sel) else (y0m + 0.45 * hm)
    else:
        lh_x, lh_y = cx_body - 0.25 * hm, y0m + 0.45 * hm
        rh_x, rh_y = cx_body + 0.25 * hm, y0m + 0.45 * hm

    # Mid-forearm point (halfway from screen-right elbow/armpit toward right hand)
    fa_x = 0.55 * rh_x + 0.45 * (cx_body + 0.14 * hm)
    fa_y = 0.55 * rh_y + 0.45 * (ap_ry + 0.10 * hm)

    ear_rad = 0.032 * hm
    ap_rad = 0.048 * hm
    hd_rad = 0.068 * hm
    cr_rad = 0.048 * hm
    fa_rad = 0.052 * hm

    return [
        ("full_face", "Full Face", _make_square_box(y0m - 0.005 * hm, y0m + 0.155 * hm, cx_head - 0.078 * hm, cx_head + 0.078 * hm, h, w)),
        ("lips_chin_throat", "Lips / Chin / Throat", _make_square_box(y0m + 0.088 * hm, y0m + 0.172 * hm, cx_head - 0.054 * hm, cx_head + 0.054 * hm, h, w)),
        ("left_ear", "Screen-Left Ear", _make_square_box(ey_mid - ear_rad, ey_mid + ear_rad, ex_min - 0.4 * ear_rad, ex_min + 1.6 * ear_rad, h, w)),
        ("right_ear", "Screen-Right Ear", _make_square_box(ey_mid - ear_rad, ey_mid + ear_rad, ex_max - 1.6 * ear_rad, ex_max + 0.4 * ear_rad, h, w)),
        ("left_armpit", "Screen-Left Armpit", _make_square_box(ap_ly - ap_rad, ap_ly + ap_rad, ap_lx - ap_rad, ap_lx + ap_rad, h, w)),
        ("right_armpit", "Screen-Right Armpit", _make_square_box(ap_ry - ap_rad, ap_ry + ap_rad, ap_rx - ap_rad, ap_rx + ap_rad, h, w)),
        ("forearm_rim", "Forearm & Rim", _make_square_box(fa_y - fa_rad, fa_y + fa_rad, fa_x - fa_rad, fa_x + fa_rad, h, w)),
        ("left_hand", "Screen-Left Hand", _make_square_box(lh_y - hd_rad, lh_y + hd_rad, lh_x - hd_rad, lh_x + hd_rad, h, w)),
        ("right_hand", "Screen-Right Hand", _make_square_box(rh_y - hd_rad, rh_y + hd_rad, rh_x - hd_rad, rh_x + hd_rad, h, w)),
        ("crotch_pelvis", "Crotch Arch", _make_square_box(crotch_y - cr_rad, crotch_y + cr_rad, crotch_x - cr_rad, crotch_x + cr_rad, h, w)),
        ("feet_toes", "Feet & Toes", _make_square_box(y0m + 0.895 * hm, y0m + 1.005 * hm, cx_body - 0.095 * hm, cx_body + 0.095 * hm, h, w)),
    ]


def _make_zoomed_camera(cam_full: CameraModel, box_yxyx: tuple[int, int, int, int], zoom_px: int) -> CameraModel:
    """Create an exact zoomed sub-window CameraModel covering `(r0..r1, c0..c1)` at `zoom_px x zoom_px`."""
    r0, r1, c0, c1 = box_yxyx
    side = float(max(1, c1 - c0))
    scale = float(zoom_px) / side
    if cam_full.camera_mode == "ortho":
        return CameraModel(
            cam_pos=cam_full.cam_pos.copy(),
            right=cam_full.right.copy(),
            up=cam_full.up.copy(),
            fwd=cam_full.fwd.copy(),
            width=zoom_px,
            height=zoom_px,
            camera_mode="ortho",
            fx=0.0,
            cx=(cam_full.cx - float(c0)) * scale,
            cy=(cam_full.cy - float(r0)) * scale,
            ortho_scale_m=cam_full.ortho_scale_m * (side / float(cam_full.width)),
        )
    return CameraModel(
        cam_pos=cam_full.cam_pos.copy(),
        right=cam_full.right.copy(),
        up=cam_full.up.copy(),
        fwd=cam_full.fwd.copy(),
        width=zoom_px,
        height=zoom_px,
        camera_mode="pinhole",
        fx=cam_full.fx * scale,
        cx=(cam_full.cx - float(c0)) * scale,
        cy=(cam_full.cy - float(r0)) * scale,
        ortho_scale_m=0.0,
    )


def _barycentric_phong_normals_cam(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    cam: CameraModel,
    tri_ids: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
) -> np.ndarray:
    """Exact barycentric-interpolated Phong smooth normals matching Three.js / Blender shading."""
    uv, _ = cam.project(v_bl)
    tv = faces[tri_ids]
    p0 = uv[tv[:, 0]]
    p1 = uv[tv[:, 1]]
    p2 = uv[tv[:, 2]]
    px = xs.astype(np.float64)
    py = ys.astype(np.float64)
    v0x, v0y = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
    v1x, v1y = p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1]
    v2x, v2y = px - p0[:, 0], py - p0[:, 1]
    denom = v0x * v1y - v1x * v0y
    valid_d = np.abs(denom) > 1e-8
    safe = np.where(valid_d, denom, 1.0)
    b1 = np.where(valid_d, (v2x * v1y - v1x * v2y) / safe, 1.0 / 3.0)
    b2 = np.where(valid_d, (v0x * v2y - v2x * v0y) / safe, 1.0 / 3.0)
    b0 = 1.0 - b1 - b2
    b0 = np.clip(b0, 0.0, 1.0)
    b1 = np.clip(b1, 0.0, 1.0)
    b2 = np.clip(b2, 0.0, 1.0)
    bsum = np.maximum(1e-8, b0 + b1 + b2)
    b0, b1, b2 = (b0 / bsum)[:, None], (b1 / bsum)[:, None], (b2 / bsum)[:, None]
    nw_s = unit_vectors(b0 * vn[tv[:, 0]] + b1 * vn[tv[:, 1]] + b2 * vn[tv[:, 2]])
    return unit_vectors(cam.world_normals_to_cam(nw_s)).astype(np.float32)


def _rasterize_view_channels(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    fn: np.ndarray,
    cam: CameraModel,
    *,
    cull_to_frame: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize (hit_mask, smooth_normals_cam, flat_normals_cam, depth_m)."""
    if cull_to_frame:
        uv_all, _ = cam.project(v_bl)
        pad = 24.0
        in_v = (
            (uv_all[:, 0] >= -pad)
            & (uv_all[:, 0] <= cam.width + pad)
            & (uv_all[:, 1] >= -pad)
            & (uv_all[:, 1] <= cam.height + pad)
        )
        keep_f = np.flatnonzero(in_v[faces].any(axis=1))
        if len(keep_f) == 0:
            h, w = cam.height, cam.width
            return (
                np.zeros((h, w), dtype=bool),
                np.zeros((h, w, 3), dtype=np.float32),
                np.zeros((h, w, 3), dtype=np.float32),
                np.full((h, w), np.inf, dtype=np.float32),
            )
        sub_f = faces[keep_f]
        uniq_v, inv_f = np.unique(sub_f.ravel(), return_inverse=True)
        local_f = inv_f.reshape(-1, 3).astype(np.int32)
        v_sub = v_bl[uniq_v]
        vn_sub = vn[uniq_v]
        tb_loc, z_ren = rasterize_triangle_id_and_depth(v_sub, local_f, cam)
        h, w = tb_loc.shape
        hit = tb_loc >= 0
        sn = np.zeros((h, w, 3), dtype=np.float32)
        fn_img = np.zeros((h, w, 3), dtype=np.float32)
        ys, xs = np.nonzero(hit)
        if len(xs):
            loc_tids = tb_loc[ys, xs]
            orig_tri_ids = keep_f[loc_tids]
            sn[ys, xs] = _barycentric_phong_normals_cam(v_sub, local_f, vn_sub, cam, loc_tids, ys, xs)
            fn_img[ys, xs] = unit_vectors(cam.world_normals_to_cam(fn[orig_tri_ids])).astype(np.float32)
        return hit, sn, fn_img, z_ren

    tb, z_ren = rasterize_triangle_id_and_depth(v_bl, faces, cam)
    h, w = tb.shape
    hit = tb >= 0
    sn = np.zeros((h, w, 3), dtype=np.float32)
    fn_img = np.zeros((h, w, 3), dtype=np.float32)
    ys, xs = np.nonzero(hit)
    if len(xs):
        tri_ids = tb[ys, xs]
        sn[ys, xs] = _barycentric_phong_normals_cam(v_bl, faces, vn, cam, tri_ids, ys, xs)
        fn_img[ys, xs] = unit_vectors(cam.world_normals_to_cam(fn[tri_ids])).astype(np.float32)
    return hit, sn, fn_img, z_ren


def _prep_view_arrays(
    vspec: dict[str, Any],
    v_bl: np.ndarray,
    faces: np.ndarray,
    work_res: int,
) -> dict[str, Any]:
    """Load both native-resolution and work-resolution reference arrays and cameras."""
    cam_d = dict(vspec["camera"])
    if "target_blender_m" not in cam_d and "target_gltf_m" in cam_d:
        tg = cam_d["target_gltf_m"]
        cam_d["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]

    # Native normal/mask resolution (e.g. 2218x3328 for full body, 320x320 for synthetic tests)
    n_rgb_nat = np.asarray(Image.open(vspec["normal_path"]).convert("RGB"), dtype=np.uint8)
    nh, nw = n_rgb_nat.shape[:2]
    rgb_full = np.asarray(Image.open(vspec["image_path"]).convert("RGB"), dtype=np.uint8)
    rgb_nat = cv2.resize(rgb_full, (nw, nh), interpolation=cv2.INTER_AREA) if rgb_full.shape[:2] != (nh, nw) else rgb_full

    if vspec.get("mask_path") and Path(vspec["mask_path"]).is_file():
        m_raw = np.asarray(Image.open(vspec["mask_path"]).convert("L"), dtype=np.uint8) > 127
        mask_nat = cv2.resize(m_raw.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127 if m_raw.shape[:2] != (nh, nw) else m_raw
    else:
        mask_nat = np.any(rgb_nat < 245, axis=-1)

    cam_nat = CameraModel.from_orbit_dict(cam_d, width=nw, height=nh)

    # Work-resolution arrays for fast global & locked-view checks + orientation sign detection
    sc = float(work_res) / float(max(nh, nw))
    w, h = max(256, int(round(nw * sc))), max(256, int(round(nh * sc)))
    rgb = cv2.resize(rgb_nat, (w, h), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask_nat.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    cam = CameraModel.from_orbit_dict(cam_d, width=w, height=h)
    n_rgb = cv2.resize(n_rgb_nat, (w, h), interpolation=cv2.INTER_AREA)
    n_ref, signs, _ = auto_orient_normal_map(decode_normal_map(n_rgb, blur_sigma=0.20), v_bl, faces, cam, mask)

    # Apply identical verified orientation signs to native normal map
    n_nat_raw = decode_normal_map(n_rgb_nat, blur_sigma=0.0)
    n_ref_nat = np.stack([n_nat_raw[..., 0] * signs[0], n_nat_raw[..., 1] * signs[1], n_nat_raw[..., 2]], axis=-1)
    n_ref_nat /= np.maximum(1e-6, np.linalg.norm(n_ref_nat, axis=-1, keepdims=True))

    depth_ref = None
    if vspec.get("depth_path") and Path(vspec["depth_path"]).is_file():
        d_raw = np.asarray(Image.open(vspec["depth_path"]).convert("L"), dtype=np.float32) / 255.0
        depth_ref = cv2.resize(d_raw, (w, h), interpolation=cv2.INTER_AREA)

    return {
        "view_name": str(vspec["view_name"]),
        "w": w,
        "h": h,
        "nw": nw,
        "nh": nh,
        "rgb": rgb,
        "mask": mask,
        "cam": cam,
        "n_rgb": n_rgb,
        "n_ref": n_ref.astype(np.float32),
        "rgb_nat": rgb_nat,
        "mask_nat": mask_nat,
        "cam_nat": cam_nat,
        "n_rgb_nat": n_rgb_nat,
        "n_ref_nat": n_ref_nat.astype(np.float32),
        "signs": signs,
        "depth_ref": depth_ref,
    }


def _evaluate_zoomed_box(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    fn: np.ndarray,
    vdata: dict[str, Any],
    box_nat: tuple[int, int, int, int],
    *,
    zoom_px: int = 320,
) -> dict[str, Any]:
    """Rasterize one anatomical box with a native zoomed camera (`zoom_px x zoom_px`) and compute all metrics."""
    r0, r1, c0, c1 = box_nat
    cam_z = _make_zoomed_camera(vdata["cam_nat"], box_nat, zoom_px)
    hit, sn, fn_img, _ = _rasterize_view_channels(v_bl, faces, vn, fn, cam_z, cull_to_frame=True)

    rgb_z = cv2.resize(vdata["rgb_nat"][r0:r1, c0:c1], (zoom_px, zoom_px), interpolation=cv2.INTER_AREA)
    n_rgb_z = cv2.resize(vdata["n_rgb_nat"][r0:r1, c0:c1], (zoom_px, zoom_px), interpolation=cv2.INTER_AREA)
    n_ref_z = cv2.resize(vdata["n_ref_nat"][r0:r1, c0:c1], (zoom_px, zoom_px), interpolation=cv2.INTER_AREA)
    n_ref_z /= np.maximum(1e-6, np.linalg.norm(n_ref_z, axis=-1, keepdims=True))
    mask_z = cv2.resize(vdata["mask_nat"][r0:r1, c0:c1].astype(np.uint8) * 255, (zoom_px, zoom_px), interpolation=cv2.INTER_NEAREST) > 127

    both = hit & mask_z
    interior = cv2.erode(both.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    iou = float((hit & mask_z).sum()) / max(1, int((hit | mask_z).sum()))
    n_px = int(interior.sum())

    ang_err = np.zeros((zoom_px, zoom_px), dtype=np.float32)
    if np.any(both):
        ang_err[both] = np.rad2deg(np.arccos(np.clip(np.sum(sn[both] * n_ref_z[both], axis=-1), -1.0, 1.0)))

    turn_ref = _in_mask_neighbor_turn_deg(n_ref_z, interior)
    turn_smooth = _in_mask_neighbor_turn_deg(sn, interior)
    turn_flat = _in_mask_neighbor_turn_deg(fn_img, interior)
    excess_smooth = np.where(interior, np.maximum(0.0, turn_smooth - 1.25 * turn_ref - 1.5), 0.0)
    excess_flat = np.where(interior, np.maximum(0.0, turn_flat - 1.25 * turn_ref - 2.0), 0.0)

    hf_excess_deg, hf_ripple_pct, ripple_mask = _high_freq_striping_metrics(sn, n_ref_z, interior, sigma_px=3.0)

    ppm = cam_z.px_per_m_ortho if cam_z.camera_mode == "ortho" else float(zoom_px) / 0.25
    mm_per_px = 1000.0 / max(10.0, ppm)

    ev = ang_err[interior] if n_px > 0 else np.zeros(1, dtype=np.float32)
    es = excess_smooth[interior] if n_px > 0 else np.zeros(1, dtype=np.float32)
    ef = excess_flat[interior] if n_px > 0 else np.zeros(1, dtype=np.float32)

    return {
        "px_count": n_px,
        "mm_per_px": round(mm_per_px, 3),
        "iou": round(iou, 4),
        "normal_med_deg": round(float(np.median(ev)), 2),
        "normal_p95_deg": round(float(np.percentile(ev, 95)), 2),
        "pct_gt_20deg": round(float((ev > 20.0).mean() * 100.0), 2),
        "pct_gt_30deg": round(float((ev > 30.0).mean() * 100.0), 2),
        "abrupt_smooth_gt5_pct": round(float((es > 5.0).mean() * 100.0), 2),
        "abrupt_smooth_gt15_pct": round(float((es > 15.0).mean() * 100.0), 2),
        "abrupt_smooth_p99_deg": round(float(np.percentile(es, 99)), 2),
        "abrupt_flat_gt10_pct": round(float((ef > 10.0).mean() * 100.0), 2),
        "abrupt_flat_gt20_pct": round(float((ef > 20.0).mean() * 100.0), 2),
        "abrupt_flat_p99_deg": round(float(np.percentile(ef, 99)), 2),
        "hf_excess_deg": round(hf_excess_deg, 2),
        "hf_ripple_pct": round(hf_ripple_pct, 2),
        "_vis": {
            "rgb": rgb_z,
            "n_rgb": n_rgb_z,
            "sn": sn,
            "hit": hit,
            "both": both,
            "ang_err": ang_err,
            "excess_smooth": excess_smooth,
            "excess_flat": excess_flat,
            "ripple_mask": ripple_mask,
        },
    }


def audit_view_regions_and_turns(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    fn: np.ndarray,
    vdata: dict[str, Any],
    *,
    scope: str = "whole_body",
    zoom_px: int = 320,
    thresholds: dict[str, Any] = DEFAULT_THRESHOLDS,
    out_zoom_sheet_path: Path | None = None,
) -> dict[str, Any]:
    """Score native zoomed-camera regional normal errors, abrupt turns, and corduroy striping."""
    vname = vdata["view_name"]
    mask = vdata["mask"]
    n_ref = vdata["n_ref"]
    cam = vdata["cam"]
    signs = vdata["signs"]

    # Fast global pass for full-view IoU and depth-layer occlusion boundary check
    hit_g, sn_g, fn_g, _ = _rasterize_view_channels(v_bl, faces, vn, fn, cam)
    both_g = hit_g & mask
    interior_g = cv2.erode(both_g.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    ang_g = np.zeros(mask.shape, dtype=np.float32)
    if np.any(both_g):
        ang_g[both_g] = np.rad2deg(np.arccos(np.clip(np.sum(sn_g[both_g] * n_ref[both_g], axis=-1), -1.0, 1.0)))
    turn_ref_g = _in_mask_neighbor_turn_deg(n_ref, interior_g)
    turn_sm_g = _in_mask_neighbor_turn_deg(sn_g, interior_g)
    turn_fl_g = _in_mask_neighbor_turn_deg(fn_g, interior_g)
    ex_sm_g = np.where(interior_g, np.maximum(0.0, turn_sm_g - 1.25 * turn_ref_g - 1.5), 0.0)
    ex_fl_g = np.where(interior_g, np.maximum(0.0, turn_fl_g - 1.25 * turn_ref_g - 2.0), 0.0)

    layer_edge_bad_pct: float | None = None
    layer_edge_px = 0
    if vdata["depth_ref"] is not None:
        d = vdata["depth_ref"]
        gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
        dmag = np.sqrt(gx * gx + gy * gy)
        step_edges = interior_g & (dmag > 0.045)
        step_band = (cv2.dilate(step_edges.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0) & interior_g
        layer_edge_px = int(step_band.sum())
        if layer_edge_px >= 25:
            bad_layer = step_band & ((ang_g > 25.0) | (ex_sm_g > 12.0))
            layer_edge_bad_pct = round(float(bad_layer.sum() / layer_edge_px * 100.0), 2)

    is_front = vname.lower() in {"front", "front_0", "step_0_front"}
    med_lim = float(thresholds["max_region_med_deg_front"] if is_front else thresholds["max_region_med_deg_other"])
    p95_lim = float(thresholds["max_region_p95_deg_front"] if is_front else thresholds["max_region_p95_deg_other"])
    smooth15_lim = float(thresholds["max_region_abrupt_smooth_gt15_pct"])
    flat20_lim = float(thresholds["max_region_abrupt_flat_gt20_pct"])
    hf_deg_lim = float(thresholds["max_region_hf_excess_deg"])
    hf_pct_lim = float(thresholds["max_region_hf_ripple_pct"])
    iou_lim = float(thresholds["min_region_iou_front"]) if is_front else 0.0

    # Locate anatomical boxes directly on the NATIVE-resolution mask (e.g. 2218x3328)!
    boxes = _detect_anatomical_boxes(vdata["mask_nat"], scope=scope)
    regions_out: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    rows_img = []

    l_dir = unit_vectors(np.array([[0.42, 0.36, 0.83]]))[0]
    for rkey, rlabel, box_nat in boxes:
        zres = _evaluate_zoomed_box(v_bl, faces, vn, fn, vdata, box_nat, zoom_px=zoom_px)
        vis = zres.pop("_vis")
        if zres["px_count"] < 20:
            continue

        rflags: list[str] = []
        if zres["normal_med_deg"] > med_lim:
            rflags.append(f"med={zres['normal_med_deg']}deg>{med_lim:.1f}")
        if zres["normal_p95_deg"] > p95_lim:
            rflags.append(f"p95={zres['normal_p95_deg']}deg>{p95_lim:.1f}")
        if zres["abrupt_smooth_gt15_pct"] > smooth15_lim:
            rflags.append(f"sm>15={zres['abrupt_smooth_gt15_pct']}%>{smooth15_lim:.1f}%")
        if zres["abrupt_flat_gt20_pct"] > flat20_lim:
            rflags.append(f"fl>20={zres['abrupt_flat_gt20_pct']}%>{flat20_lim:.1f}%")
        if zres["hf_excess_deg"] > hf_deg_lim:
            rflags.append(f"hf_stripe={zres['hf_excess_deg']}deg>{hf_deg_lim:.1f}")
        if zres["hf_ripple_pct"] > hf_pct_lim:
            rflags.append(f"hf_ripple={zres['hf_ripple_pct']}%>{hf_pct_lim:.1f}%")
        if is_front and iou_lim > 0.0 and zres["iou"] < iou_lim:
            rflags.append(f"IoU={zres['iou']}<{iou_lim:.2f}")

        zres["label"] = rlabel
        zres["box_nat_yxyx"] = list(box_nat)
        zres["passed"] = len(rflags) == 0
        zres["flags"] = rflags
        regions_out[rkey] = zres
        if rflags:
            failed.append(f"{vname}/{rkey}: " + ", ".join(rflags))

        if out_zoom_sheet_path is not None:
            sn = vis["sn"]
            hit = vis["hit"]
            both = vis["both"]
            sn_vis = np.stack([-sn[..., 0] * signs[0], sn[..., 1] * signs[1], sn[..., 2]], axis=-1)
            sn_rgb = np.clip((sn_vis + 1.0) * 127.5, 0, 255).astype(np.uint8)
            sn_rgb[~hit] = 0
            lit = np.clip(np.sum(sn * l_dir[None, None, :], axis=-1) * 0.78 + 0.20, 0.05, 1.0)
            clay = np.where(hit[..., None], (lit[..., None] * np.array([208, 204, 199])).astype(np.uint8), 24)

            t_err = np.clip(vis["ang_err"] / 20.0, 0.0, 1.0)
            err_vis = np.full((zoom_px, zoom_px, 3), 24, dtype=np.uint8)
            err_vis[both, 0] = np.clip(np.minimum(1.0, t_err[both] * 2.0) * 235 + 20, 0, 255).astype(np.uint8)
            err_vis[both, 1] = np.clip(np.minimum(1.0, (1.0 - t_err[both]) * 2.0) * 215 + 20, 0, 255).astype(np.uint8)
            err_vis[both, 2] = 35
            err_vis[vis["ripple_mask"]] = [255, 255, 0]       # Yellow = corduroy / HF striping
            err_vis[vis["excess_smooth"] > 10.0] = [0, 245, 255]  # Cyan = abrupt smooth turn
            err_vis[vis["excess_flat"] > 20.0] = [255, 0, 220]    # Magenta = abrupt flat turn

            tile_sz = 260
            col_imgs = [
                ("1. Ref Photo", vis["rgb"]),
                ("2. Ref Normal", vis["n_rgb"]),
                ("3. Sculpt Clay (Zoom)", clay),
                ("4. Sculpt Normal (Zoom)", sn_rgb),
                ("5. Err / Yel=Stripe / Cyn=Sm / Mag=Fl", err_vis),
            ]
            panels = []
            for cname, img in col_imgs:
                tile = cv2.resize(img, (tile_sz, tile_sz), interpolation=cv2.INTER_AREA)
                cv2.rectangle(tile, (0, tile_sz - 22), (tile_sz, tile_sz), (16, 18, 22), -1)
                cv2.putText(tile, cname[:34], (5, tile_sz - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 232, 240), 1, cv2.LINE_AA)
                panels.append(tile)
            row = np.hstack(panels)
            hdr = np.full((28, row.shape[1], 3), (18, 22, 26), dtype=np.uint8)
            color = (120, 235, 165) if zres["passed"] else (255, 120, 100)
            status = "PASS" if zres["passed"] else "FAIL"
            txt = (
                f"[{status}] {vname} / {rlabel} ({zres['mm_per_px']}mm/px) | "
                f"med={zres['normal_med_deg']} p95={zres['normal_p95_deg']} | "
                f"stripe={zres['hf_excess_deg']}deg ({zres['hf_ripple_pct']}%) | "
                f"sm>15={zres['abrupt_smooth_gt15_pct']}% fl>20={zres['abrupt_flat_gt20_pct']}% | IoU={zres['iou']}"
            )
            cv2.putText(hdr, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)
            rows_img.append(np.vstack([hdr, row]))

    if layer_edge_bad_pct is not None and layer_edge_bad_pct > float(thresholds["max_layer_edge_bad_pct"]):
        failed.append(
            f"{vname}/layer_edges: bad={layer_edge_bad_pct:.2f}% "
            f"(limit {thresholds['max_layer_edge_bad_pct']}%)"
        )

    sheet_saved = None
    if out_zoom_sheet_path is not None and rows_img:
        out_zoom_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(rows_img)).save(out_zoom_sheet_path)
        sheet_saved = str(out_zoom_sheet_path)

    return {
        "passed": len(failed) == 0,
        "failed_checks": failed,
        "view_name": vname,
        "silhouette_iou": round(float((hit_g & mask).sum()) / max(1, int((hit_g | mask).sum())), 4),
        "global_interior_med_deg": round(float(np.median(ang_g[interior_g])), 2) if np.any(interior_g) else 0.0,
        "global_interior_p95_deg": round(float(np.percentile(ang_g[interior_g], 95)), 2) if np.any(interior_g) else 0.0,
        "global_abrupt_smooth_gt15_pct": round(float((ex_sm_g[interior_g] > 15.0).mean() * 100.0), 2) if np.any(interior_g) else 0.0,
        "global_abrupt_flat_gt20_pct": round(float((ex_fl_g[interior_g] > 20.0).mean() * 100.0), 2) if np.any(interior_g) else 0.0,
        "layer_edge_px": layer_edge_px,
        "layer_edge_bad_pct": layer_edge_bad_pct,
        "regions": regions_out,
        "zoom_sheet_path": sheet_saved,
    }


def audit_locked_views(
    locked_glb: Path,
    candidate_glb: Path,
    vdata_map: dict[str, dict[str, Any]],
    locked_view_names: list[str],
    *,
    thresholds: dict[str, Any] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Verify zero drift / zero regression on previously locked views."""
    v0, f0, _ = _load_primary_mesh(locked_glb)
    v1, f1, _ = _load_primary_mesh(candidate_glb)
    vn0 = compute_vertex_normals(v0, f0)
    vn1 = compute_vertex_normals(v1, f1)
    fn0, _ = _compute_face_normals(v0, f0)
    fn1, _ = _compute_face_normals(v1, f1)
    same_topo = (len(v0) == len(v1)) and (len(f0) == len(f1)) and bool(np.array_equal(f0, f1))

    per_view: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    for vn_name in locked_view_names:
        if vn_name not in vdata_map:
            continue
        vd = vdata_map[vn_name]
        cam = vd["cam"]
        mask = vd["mask"]
        hit0, sn0, _, z0 = _rasterize_view_channels(v0, f0, vn0, fn0, cam)
        hit1, sn1, _, z1 = _rasterize_view_channels(v1, f1, vn1, fn1, cam)
        both = hit0 & hit1 & mask
        interior = cv2.erode(both.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        if not np.any(interior):
            continue
        ndiff = np.rad2deg(np.arccos(np.clip(np.sum(sn0[interior] * sn1[interior], axis=-1), -1.0, 1.0)))
        zdiff_mm = np.abs(z1[interior] - z0[interior]) * 1000.0
        iou0 = float((hit0 & mask).sum()) / max(1, int((hit0 | mask).sum()))
        iou1 = float((hit1 & mask).sum()) / max(1, int((hit1 | mask).sum()))

        n_p95 = float(np.percentile(ndiff, 95))
        z_p95 = float(np.percentile(zdiff_mm, 95))
        entry: dict[str, Any] = {
            "same_topology": same_topo,
            "normal_drift_med_deg": round(float(np.median(ndiff)), 4),
            "normal_drift_p95_deg": round(n_p95, 4),
            "normal_drift_pct_gt_1deg": round(float((ndiff > 1.0).mean() * 100.0), 3),
            "depth_drift_p95_mm": round(z_p95, 4),
            "iou_before": round(iou0, 4),
            "iou_after": round(iou1, 4),
            "iou_delta": round(iou1 - iou0, 4),
        }

        if same_topo:
            tb0, _ = rasterize_triangle_id_and_depth(v0, f0, cam)
            vis_tris = np.unique(tb0[interior])
            vis_tris = vis_tris[vis_tris >= 0]
            if len(vis_tris):
                cam_fn = cam.world_normals_to_cam(fn0[vis_tris])
                good_tris = vis_tris[cam_fn[:, 2] > 0.35]
                if len(good_tris):
                    vidx = np.unique(f0[good_tris])
                    vdrift_mm = np.linalg.norm(v1[vidx] - v0[vidx], axis=1) * 1000.0
                    vp99 = float(np.percentile(vdrift_mm, 99))
                    vmax = float(vdrift_mm.max())
                    entry["vertex_drift_p99_mm"] = round(vp99, 5)
                    entry["vertex_drift_max_mm"] = round(vmax, 5)
                    if vp99 > float(thresholds["max_locked_vertex_p99_mm"]):
                        failed.append(
                            f"locked_{vn_name}_vertex_drift_p99={vp99:.4f}mm "
                            f"(limit {thresholds['max_locked_vertex_p99_mm']}mm)"
                        )

        if n_p95 > float(thresholds["max_locked_normal_p95_deg"]):
            failed.append(
                f"locked_{vn_name}_normal_drift_p95={n_p95:.3f}deg "
                f"(limit {thresholds['max_locked_normal_p95_deg']}deg)"
            )
        if z_p95 > float(thresholds["max_locked_depth_p95_mm"]):
            failed.append(
                f"locked_{vn_name}_depth_drift_p95={z_p95:.3f}mm "
                f"(limit {thresholds['max_locked_depth_p95_mm']}mm)"
            )
        per_view[vn_name] = entry

    return {"passed": len(failed) == 0, "failed_checks": failed, "views": per_view}


def trace_substeps(
    step_glbs: list[Path],
    vdata_map: dict[str, dict[str, Any]],
    patches: list[dict[str, Any]],
    *,
    zoom_px: int = 240,
    out_trace_sheet_path: Path | None = None,
) -> dict[str, Any]:
    """Trace failing zoomed regions across ordered solver sub-steps at native zoomed resolution."""
    if not step_glbs or not patches:
        return {"steps": [], "patches": [], "trace_sheet_path": None}

    step_names = [p.stem for p in step_glbs]
    step_meshes = []
    for p in step_glbs:
        v_bl, faces, _ = _load_primary_mesh(p)
        vn = compute_vertex_normals(v_bl, faces)
        fn, _ = _compute_face_normals(v_bl, faces)
        step_meshes.append((p.stem, v_bl, faces, vn, fn))

    results: list[dict[str, Any]] = []
    sheet_rows = []

    for patch in patches[:4]:
        vname = patch["view_name"]
        if vname not in vdata_map:
            continue
        vd = vdata_map[vname]
        box_nat = tuple(patch["box_nat_yxyx"])
        r0, r1, c0, c1 = box_nat
        signs = vd["signs"]

        series = []
        strip_tiles = []
        ref_tile = cv2.resize(vd["n_rgb_nat"][r0:r1, c0:c1], (180, 180), interpolation=cv2.INTER_AREA)
        cv2.rectangle(ref_tile, (0, 160), (180, 180), (16, 18, 22), -1)
        cv2.putText(ref_tile, "Ref Normal", (6, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 235, 180), 1, cv2.LINE_AA)
        strip_tiles.append(ref_tile)

        for sname, v_bl, faces, vn, fn in step_meshes:
            zres = _evaluate_zoomed_box(v_bl, faces, vn, fn, vd, box_nat, zoom_px=zoom_px)
            vis = zres.pop("_vis")
            rec = {
                "step": sname,
                "normal_med_deg": zres["normal_med_deg"],
                "normal_p95_deg": zres["normal_p95_deg"],
                "hf_excess_deg": zres["hf_excess_deg"],
                "hf_ripple_pct": zres["hf_ripple_pct"],
                "abrupt_smooth_gt15_pct": zres["abrupt_smooth_gt15_pct"],
                "abrupt_flat_gt20_pct": zres["abrupt_flat_gt20_pct"],
            }
            series.append(rec)

            sn = vis["sn"]
            sn_vis = np.stack([-sn[..., 0] * signs[0], sn[..., 1] * signs[1], sn[..., 2]], axis=-1)
            sn_rgb = np.clip((sn_vis + 1.0) * 127.5, 0, 255).astype(np.uint8)
            sn_rgb[~vis["hit"]] = 0
            tile = cv2.resize(sn_rgb, (180, 180), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 160), (180, 180), (16, 18, 22), -1)
            cv2.putText(
                tile,
                f"{sname[:10]} st={rec['hf_excess_deg']:.1f}",
                (4, 175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (225, 232, 240),
                1,
                cv2.LINE_AA,
            )
            strip_tiles.append(tile)

        worst_jump_step = None
        worst_jump_score = 0.0
        for i in range(1, len(series)):
            prev, cur = series[i - 1], series[i]
            dp95 = cur["normal_p95_deg"] - prev["normal_p95_deg"]
            dsm = cur["abrupt_smooth_gt15_pct"] - prev["abrupt_smooth_gt15_pct"]
            dhf = cur["hf_excess_deg"] - prev["hf_excess_deg"]
            score = max(0.0, dp95) + 4.0 * max(0.0, dsm) + 8.0 * max(0.0, dhf)
            if score > worst_jump_score:
                worst_jump_score = score
                worst_jump_step = cur["step"]

        results.append(
            {
                "label": patch["label"],
                "view_name": vname,
                "box_nat_yxyx": list(box_nat),
                "largest_regression_step": worst_jump_step,
                "series": series,
            }
        )
        if strip_tiles:
            row = np.hstack(strip_tiles)
            hdr = np.full((26, row.shape[1], 3), (18, 22, 26), dtype=np.uint8)
            cv2.putText(
                hdr,
                f"Sub-step trace: {vname}/{patch['label']} | largest jump at: {worst_jump_step or 'none'}",
                (8, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (250, 200, 110),
                1,
                cv2.LINE_AA,
            )
            sheet_rows.append(np.vstack([hdr, row]))

    sheet_saved = None
    if out_trace_sheet_path is not None and sheet_rows:
        out_trace_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(sheet_rows)).save(out_trace_sheet_path)
        sheet_saved = str(out_trace_sheet_path)

    return {"steps": step_names, "patches": results, "trace_sheet_path": sheet_saved}


def _resolve_views(
    cameras_json: Path,
    views_dir: Path,
    maps_dir: Path,
    selected_views: list[str] | None,
) -> list[dict[str, Any]]:
    raw = json.loads(cameras_json.read_text())
    cam_views = raw["views"] if "views" in raw else raw
    names = selected_views if selected_views else list(cam_views.keys())
    specs: list[dict[str, Any]] = []
    for vn in names:
        if vn not in cam_views:
            raise ValueError(f"Requested view '{vn}' not found in {cameras_json}. Available: {list(cam_views.keys())}")
        cam_entry = cam_views[vn]
        cam_d = cam_entry["camera"] if isinstance(cam_entry, dict) and "camera" in cam_entry else cam_entry
        img_p = next((p for p in (views_dir / f"{vn}.png", views_dir / f"{vn}.jpg") if p.is_file()), None)
        nrm_p = maps_dir / f"{vn}_normal.png"
        msk_p = maps_dir / f"{vn}_mask.png"
        dep_p = maps_dir / f"{vn}_depth.png"
        if img_p is None or not nrm_p.is_file():
            if selected_views:
                raise ValueError(f"Missing photo or normal map for view '{vn}' in {views_dir} / {maps_dir}")
            continue
        specs.append(
            {
                "view_name": vn,
                "camera": cam_d,
                "image_path": str(img_p),
                "normal_path": str(nrm_p),
                "mask_path": str(msk_p) if msk_p.is_file() else None,
                "depth_path": str(dep_p) if dep_p.is_file() else None,
            }
        )
    if not specs:
        raise ValueError(f"No valid views found matching {cameras_json} in {views_dir} and {maps_dir}")
    return specs


def run_sculpt_audit(
    mesh_path: Path,
    cameras_json: Path,
    views_dir: Path,
    maps_dir: Path,
    *,
    views: list[str] | None = None,
    base_mesh: Path | None = None,
    locked_mesh: Path | None = None,
    locked_views: list[str] | None = None,
    trace_steps: list[Path] | None = None,
    out_dir: Path | None = None,
    scope: str = "whole_body",
    work_res: int = 1200,
    zoom_px: int = 320,
    check_contacts: bool = True,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all empirical checks and return a structured JSON-serializable report."""
    thr = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)

    vspecs = _resolve_views(cameras_json, views_dir, maps_dir, views)
    v_bl, faces = _load_visible_clay_scene(mesh_path)
    vn = compute_vertex_normals(v_bl, faces)
    fn, _ = _compute_face_normals(v_bl, faces)

    health = audit_mesh_health_and_nyquist(
        mesh_path, scope=scope, check_contacts=check_contacts, thresholds=thr
    )
    vdata_map = {
        vs["view_name"]: _prep_view_arrays(vs, v_bl, faces, work_res=work_res)
        for vs in vspecs
    }

    lock_rep = None
    if locked_mesh is not None and locked_views:
        lock_rep = audit_locked_views(locked_mesh, mesh_path, vdata_map, locked_views, thresholds=thr)

    per_view_regions: dict[str, dict[str, Any]] = {}
    failed_regional: list[str] = []
    zoom_sheets: dict[str, str] = {}
    for vs in vspecs:
        vname = vs["view_name"]
        sheet_p = (
            (out_dir / f"audit_regions_{vname}.png")
            if out_dir is not None and len(vspecs) > 1
            else (out_dir / "audit_regions_zoom.png" if out_dir is not None else None)
        )
        rep = audit_view_regions_and_turns(
            v_bl,
            faces,
            vn,
            fn,
            vdata_map[vname],
            scope=scope,
            zoom_px=zoom_px,
            thresholds=thr,
            out_zoom_sheet_path=sheet_p,
        )
        per_view_regions[vname] = rep
        failed_regional.extend(rep["failed_checks"])
        if rep["zoom_sheet_path"]:
            zoom_sheets[vname] = rep["zoom_sheet_path"]

    hotspot_sheet = (out_dir / "audit_hotspots.png") if out_dir is not None else None
    dmg = audit_360_surface_damage(
        base_mesh,
        mesh_path,
        vspecs,
        work_res=work_res,
        out_hotspot_sheet_path=hotspot_sheet,
        max_view_gouge_pct=float(thr["max_view_gouge_pct"]),
        max_front_patch_deg=float(thr["max_front_patch_deg"]),
        max_other_patch_deg=float(thr["max_other_patch_deg"]),
        max_rim_sawtooth_pct=float(thr["max_rim_sawtooth_pct"]),
    )

    failed_medians: list[str] = []
    for vname, vd in dmg["per_view_damage"].items():
        is_front = vname.lower() in {"front", "front_0", "step_0_front"}
        lim = float(thr["max_front_interior_med_deg"] if is_front else thr["max_other_interior_med_deg"])
        if vd["interior_med_deg"] > lim:
            failed_medians.append(f"{vname}: interior_med={vd['interior_med_deg']}deg>{lim}deg")

    trace_rep = None
    if trace_steps:
        patches: list[dict[str, Any]] = []
        for vname, rrep in per_view_regions.items():
            ranked = sorted(
                rrep["regions"].items(),
                key=lambda kv: (
                    not kv[1]["passed"],
                    kv[1]["hf_excess_deg"] * 12.0 + kv[1]["abrupt_smooth_gt15_pct"] * 8.0 + kv[1]["normal_p95_deg"],
                ),
                reverse=True,
            )
            for rkey, rm in ranked:
                if not rm["passed"] or len(patches) < 2:
                    patches.append({"view_name": vname, "label": rkey, "box_nat_yxyx": rm["box_nat_yxyx"]})
                if len(patches) >= 4:
                    break
        trace_sheet = (out_dir / "audit_substep_trace.png") if out_dir is not None else None
        trace_rep = trace_substeps(trace_steps, vdata_map, patches, out_trace_sheet_path=trace_sheet)

    all_failed = (
        list(health["failed_checks"])
        + (list(lock_rep["failed_checks"]) if lock_rep else [])
        + failed_medians
        + list(dmg["failed_checks"])
        + failed_regional
    )
    report = {
        "passed": len(all_failed) == 0,
        "failed_count": len(all_failed),
        "failed_checks": all_failed,
        "mesh_path": str(mesh_path),
        "scope": scope,
        "work_res": work_res,
        "zoom_px": zoom_px,
        "mesh_health": health,
        "locked_views": lock_rep,
        "damage_360": dmg,
        "regional_turns": per_view_regions,
        "substep_trace": trace_rep,
        "artifacts": {
            "zoom_sheets": zoom_sheets,
            "hotspot_sheet": dmg.get("hotspot_sheet_path"),
            "trace_sheet": trace_rep.get("trace_sheet_path") if trace_rep else None,
        },
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="audit_cli.py",
        description="Empirical sculpt audit, native zoomed-camera microscope, and sub-step forensics gate.",
        epilog=(
            "Examples:\n"
            "  THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.verify.sculpt_fidelity.audit_cli \\\n"
            "    --mesh web/public/sculpt-inspector/mara_makehuman_10view/steps/step_0_front.glb \\\n"
            "    --cameras workspace/mara-makehuman-10view/solved_cameras.json \\\n"
            "    --views-dir workspace/mara-makehuman-10view/views \\\n"
            "    --maps-dir workspace/mara-makehuman-10view/maps \\\n"
            "    --views front --out-dir workspace/mara-makehuman-10view/audit_s0\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mesh", type=Path, required=True, help="Sculpt GLB to audit.")
    p.add_argument("--cameras", type=Path, required=True, help="Calibrated cameras JSON (e.g. solved_cameras.json).")
    p.add_argument("--views-dir", type=Path, required=True, help="Directory of reference photos (<view>.png/.jpg).")
    p.add_argument("--maps-dir", type=Path, required=True, help="Directory of reference maps (<view>_{mask,normal,depth}.png).")
    p.add_argument("--views", type=str, default="", help="Comma-separated view names to audit (default: all with maps).")
    p.add_argument("--base-mesh", type=Path, default=None, help="Optional base GLB for 3D roughness comparison.")
    p.add_argument("--locked-mesh", type=Path, default=None, help="Optional earlier-stage GLB to check lock drift.")
    p.add_argument("--locked-views", type=str, default="", help="Comma-separated locked view names to verify non-regression.")
    p.add_argument("--trace-steps", type=str, default="", help="Comma-separated ordered sub-step GLBs for attribution.")
    p.add_argument("--trace-dir", type=Path, default=None, help="Directory of ordered *.glb sub-steps for attribution.")
    p.add_argument("--out-dir", type=Path, default=None, help="Directory to save JSON report and zoomed contact sheets.")
    p.add_argument("--scope", choices=("whole_body", "head"), default="whole_body")
    p.add_argument("--work-res", type=int, default=1200, help="Global rasterization long-edge resolution (default: 1200).")
    p.add_argument("--zoom-px", type=int, default=320, help="Per-region zoomed-camera resolution (default: 320).")
    p.add_argument("--skip-contacts", action="store_true", help="Skip swept.contacts self-intersection check.")
    p.add_argument("--thresholds-json", type=Path, default=None, help="Optional JSON overriding default gate thresholds.")
    p.add_argument("--no-gate", action="store_true", help="Always exit 0 (diagnostic mode).")
    p.add_argument("--full-json", action="store_true", help="Print full report JSON to stdout instead of compact summary.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        for req_p, label in (
            (args.mesh, "--mesh"),
            (args.cameras, "--cameras"),
            (args.views_dir, "--views-dir"),
            (args.maps_dir, "--maps-dir"),
        ):
            if not req_p.exists():
                raise ValueError(f"{label} path does not exist: {req_p}")
        views = [v.strip() for v in args.views.split(",") if v.strip()] or None
        locked_views = [v.strip() for v in args.locked_views.split(",") if v.strip()] or None
        trace_list: list[Path] = []
        if args.trace_steps:
            trace_list.extend(Path(x.strip()) for x in args.trace_steps.split(",") if x.strip())
        if args.trace_dir is not None:
            if not args.trace_dir.is_dir():
                raise ValueError(f"--trace-dir is not a directory: {args.trace_dir}")
            trace_list.extend(sorted(args.trace_dir.glob("*.glb")))
        thresholds = json.loads(args.thresholds_json.read_text()) if args.thresholds_json else None

        report = run_sculpt_audit(
            args.mesh,
            args.cameras,
            args.views_dir,
            args.maps_dir,
            views=views,
            base_mesh=args.base_mesh,
            locked_mesh=args.locked_mesh,
            locked_views=locked_views,
            trace_steps=trace_list or None,
            out_dir=args.out_dir,
            scope=args.scope,
            work_res=args.work_res,
            zoom_px=args.zoom_px,
            check_contacts=not args.skip_contacts,
            thresholds=thresholds,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.full_json:
        print(json.dumps(report, indent=2))
    else:
        compact = {
            "passed": report["passed"],
            "failed_count": report["failed_count"],
            "failed_checks": report["failed_checks"],
            "mesh_health": {
                "vertices": report["mesh_health"]["vertex_count"],
                "watertight": report["mesh_health"]["is_watertight"],
                "self_contacts": report["mesh_health"]["self_contacts"],
                "regions_edge_med_mm": {
                    k: v["edge_med_mm"] for k, v in report["mesh_health"]["regions"].items()
                },
            },
            "views": {
                vn: {
                    "interior_med_deg": vd["interior_med_deg"],
                    "worst_patch_deg": vd["worst_patch_deg"],
                    "gouge_px_pct": vd["gouge_px_pct"],
                    "rim_max_cluster_mm": vd["rim_max_cluster_mm"],
                    "webbed_pockets": vd["webbed_pocket_count"],
                    "layer_edge_bad_pct": report["regional_turns"].get(vn, {}).get("layer_edge_bad_pct"),
                    "failed_regions": [
                        rk for rk, rv in report["regional_turns"].get(vn, {}).get("regions", {}).items() if not rv["passed"]
                    ],
                }
                for vn, vd in report["damage_360"]["per_view_damage"].items()
            },
            "locked_views": report["locked_views"],
            "substep_trace": (
                [
                    {"patch": f"{p['view_name']}/{p['label']}", "largest_regression_step": p["largest_regression_step"]}
                    for p in report["substep_trace"]["patches"]
                ]
                if report["substep_trace"]
                else None
            ),
            "artifacts": report["artifacts"],
        }
        print(json.dumps(compact, indent=2))

    if not args.no_gate and not report["passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
