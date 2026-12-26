"""Six-axis quantitative metrics & visual diagnostic renderers for the Sculpt Fidelity Test Suite.

Inspired directly by Dec 18's `pipeline/multifit.py` + `web/public/characters/mara/fitting/`
(`contourMm`, `calibratedDeg`, `normalError` heatmap, `relativeDepthMm`, `landmarksMm`),
generalized to work cleanly for ANY asset class (houses, cars, props, or humans) while
providing optional People Specialist checks (`GLR vit_large` 729 landmarks, ear/eyelid/nose/lip
regional errors, and profile ear relief).
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from ...sculpt.normal_depth import calibrate_depth_irls, decode_depth_map, decode_normal_map
from ..likeness.metrics import detect_glr_landmarks, measure_ear_likeness


# ---------------------------------------------------------------------------
# Axis 1: Sub-pixel Contour Fidelity + Dec-18-style Locked Outline Overlay
# ---------------------------------------------------------------------------

def measure_contour_fidelity(
    ref_mask: np.ndarray,
    ren_mask: np.ndarray,
    *,
    px_per_mm: float,
    bottom_crop_frac: float = 1.0,
) -> dict[str, Any]:
    """Measure exact bidirectional sub-pixel contour distance in mm + IoU + missing/extra spill."""
    h, w = ref_mask.shape[:2]
    cut_y = int(round(h * float(bottom_crop_frac)))
    rm = ref_mask.astype(bool).copy()
    gm = ren_mask.astype(bool).copy()
    if cut_y < h:
        rm[cut_y:, :] = False
        gm[cut_y:, :] = False

    inter = int(np.logical_and(rm, gm).sum())
    union = int(np.logical_or(rm, gm).sum())
    ref_area = max(1, int(rm.sum()))
    iou = float(inter / max(1, union))
    missing_pct = float(np.logical_and(rm, ~gm).sum() / ref_area * 100.0)
    extra_pct = float(np.logical_and(~rm, gm).sum() / ref_area * 100.0)

    def _boundary(m: np.ndarray) -> np.ndarray:
        er = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        b = m & (~er)
        if cut_y < h:
            b[max(0, cut_y - 2) :, :] = False
        return b

    b_ref = _boundary(rm)
    b_ren = _boundary(gm)
    if not b_ref.any() or not b_ren.any():
        return {
            "sil_iou": round(iou, 4),
            "contour_med_mm": 999.0,
            "contour_mean_mm": 999.0,
            "contour_p90_mm": 999.0,
            "contour_p95_mm": 999.0,
            "missing_px_pct": round(missing_pct, 2),
            "extra_px_pct": round(extra_pct, 2),
            "outline_samples": 0,
        }

    # Sub-pixel SDF distance matching Dec 18's multifit.py convention (subtracting 0.5 px raster center)
    dt_ref = distance_transform_edt(~b_ref)
    dt_ren = distance_transform_edt(~b_ren)
    d_ren_to_ref = np.maximum(0.0, dt_ref[b_ren] - 0.5) / max(1e-4, float(px_per_mm))
    d_ref_to_ren = np.maximum(0.0, dt_ren[b_ref] - 0.5) / max(1e-4, float(px_per_mm))
    d_all = np.concatenate([d_ren_to_ref, d_ref_to_ren])

    return {
        "sil_iou": round(iou, 4),
        "contour_med_mm": round(float(np.median(d_all)), 3),
        "contour_mean_mm": round(float(np.mean(d_all)), 3),
        "contour_p90_mm": round(float(np.percentile(d_all, 90)), 3),
        "contour_p95_mm": round(float(np.percentile(d_all, 95)), 3),
        "missing_px_pct": round(missing_pct, 2),
        "extra_px_pct": round(extra_pct, 2),
        "outline_samples": int(len(d_all)),
    }


def render_outline_overlay(
    ref_rgb: np.ndarray,
    ref_mask: np.ndarray,
    ren_mask: np.ndarray,
    *,
    bottom_crop_frac: float = 1.0,
) -> np.ndarray:
    """Render Dec-18-style outline plate: reference photo + orange Ref contour + cyan 3D contour."""
    h, w = ref_rgb.shape[:2]
    cut_y = int(round(h * float(bottom_crop_frac)))
    rm = ref_mask.astype(bool).copy()
    gm = ren_mask.astype(bool).copy()
    if cut_y < h:
        rm[cut_y:, :] = False
        gm[cut_y:, :] = False

    out = ref_rgb.astype(np.float32) * 0.72 + np.full((h, w, 3), 42.0, dtype=np.float32) * 0.28
    # Subtle tint for missing (blue) and extra (amber) mask spill
    missing = rm & (~gm)
    extra = (~rm) & gm
    out[missing] = out[missing] * 0.55 + np.array([70.0, 145.0, 255.0]) * 0.45
    out[extra] = out[extra] * 0.55 + np.array([255.0, 155.0, 55.0]) * 0.45
    canvas = np.clip(out, 0, 255).astype(np.uint8)

    c_ref, _ = cv2.findContours(rm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c_ren, _ = cv2.findContours(gm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(canvas, c_ref, -1, (255, 165, 68), 2, cv2.LINE_AA)   # Orange = Reference
    cv2.drawContours(canvas, c_ren, -1, (64, 240, 210), 2, cv2.LINE_AA)   # Cyan = 3D Mesh
    return canvas


# ---------------------------------------------------------------------------
# Axis 2: Camera-Space Surface Normal Fidelity + Per-Pixel Error Heatmap
# ---------------------------------------------------------------------------

def _auto_align_normal_sign(n_obs: np.ndarray, n_ren: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float]]:
    if int(valid.sum()) < 50:
        return n_obs, (1.0, 1.0, 1.0)
    o = n_obs[valid]
    r = n_ren[valid]
    sloped = (np.abs(r[:, 0]) > 0.20) | (np.abs(r[:, 1]) > 0.20)
    if int(sloped.sum()) >= 30:
        o, r = o[sloped], r[sloped]
    best_s = (1.0, 1.0, 1.0)
    best_val = -1e9
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            for sz in (1.0, -1.0):
                sc = float(np.median(np.sum(r * (o * np.array([sx, sy, sz], dtype=np.float32)), axis=1)))
                if sc > best_val:
                    best_val = sc
                    best_s = (sx, sy, sz)
    out = n_obs.copy()
    out[..., 0] *= best_s[0]
    out[..., 1] *= best_s[1]
    out[..., 2] *= best_s[2]
    return out, best_s


def _optimal_small_rotation(n_obs_v: np.ndarray, n_ren_v: np.ndarray) -> tuple[np.ndarray, float]:
    """Kabsch SO(3) small-angle bias calibration (matching Dec 18's `normalCalibration`)."""
    # Subsample up to 4000 pixels for speed
    if len(n_obs_v) > 4000:
        step = max(1, len(n_obs_v) // 4000)
        a, b = n_obs_v[::step], n_ren_v[::step]
    else:
        a, b = n_obs_v, n_ren_v
    H = a.T @ b
    u, _, vt = np.linalg.svd(H)
    d = np.eye(3, dtype=np.float64)
    if np.linalg.det(vt.T @ u.T) < 0.0:
        d[2, 2] = -1.0
    R = vt.T @ d @ u.T
    angle_deg = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))))
    # Clamp calibration rotation to <= 12 deg so a totally wrong orientation can't be calibrated away
    if angle_deg > 12.0:
        return np.eye(3, dtype=np.float64), angle_deg
    return R, angle_deg


def measure_normal_fidelity(
    ref_normal_rgb: np.ndarray,
    ren_normal_cam: np.ndarray,
    ref_mask: np.ndarray,
    ren_mask: np.ndarray,
    *,
    bottom_crop_frac: float = 1.0,
) -> tuple[dict[str, Any], np.ndarray]:
    """Measure raw & calibrated camera-space normal error (deg) + Dec-18-style error heatmap."""
    h, w = ren_normal_cam.shape[:2]
    n_rgb = cv2.resize(ref_normal_rgb, (w, h), interpolation=cv2.INTER_AREA)
    n_obs = decode_normal_map(n_rgb, blur_sigma=0.8)

    cut_y = int(round(h * float(bottom_crop_frac)))
    overlap = ref_mask.astype(bool) & ren_mask.astype(bool)
    if cut_y < h:
        overlap[cut_y:, :] = False
    interior = cv2.erode(overlap.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
    well_facing = interior & (ren_normal_cam[..., 2] > 0.35)

    n_obs, signs = _auto_align_normal_sign(n_obs, ren_normal_cam, well_facing)

    heatmap = np.full((h, w, 3), [30, 38, 44], dtype=np.uint8)
    heatmap[overlap] = [115, 118, 122]

    if int(well_facing.sum()) < 50:
        return {
            "normal_med_deg": 90.0,
            "calibrated_normal_deg": 90.0,
            "normal_p90_deg": 90.0,
            "normal_bias_deg": 0.0,
            "normal_sign": [float(s) for s in signs],
            "valid_pixels": int(well_facing.sum()),
            "bands_deg": {},
        }, heatmap

    cos_raw = np.clip(np.sum(n_obs[well_facing] * ren_normal_cam[well_facing], axis=1), -1.0, 1.0)
    ang_raw = np.degrees(np.arccos(cos_raw))

    R_cal, bias_deg = _optimal_small_rotation(n_obs[well_facing], ren_normal_cam[well_facing])
    n_cal_all = n_obs @ R_cal.T
    cos_cal = np.clip(np.sum(n_cal_all[well_facing] * ren_normal_cam[well_facing], axis=1), -1.0, 1.0)
    ang_cal = np.degrees(np.arccos(cos_cal))

    # Regional vertical-third breakdown (asset-agnostic: upper / mid / lower; maps to brow / midface / jaw on heads)
    ys, _ = np.nonzero(well_facing)
    ymin, ymax = int(ys.min()), max(int(ys.max()), int(ys.min()) + 1)
    y_norm = (ys - ymin) / float(ymax - ymin)
    bands = {}
    for bname, lo, hi in (("upper", 0.0, 0.33), ("middle", 0.33, 0.67), ("lower", 0.67, 1.01)):
        bm = (y_norm >= lo) & (y_norm < hi)
        if int(bm.sum()) >= 20:
            bands[bname] = round(float(np.median(ang_cal[bm])), 2)

    # Render Dec-18-style normal error heatmap (0 deg = teal, 15 deg = sand/yellow, 35+ deg = crimson)
    cos_full = np.clip(np.sum(n_cal_all * ren_normal_cam, axis=-1), -1.0, 1.0)
    ang_full = np.degrees(np.arccos(cos_full))
    t = np.clip(ang_full / 35.0, 0.0, 1.0)
    # 3-stop perceptual palette matching Dec 18's front-error.jpg: teal -> warm yellow -> deep red
    c0 = np.array([46, 178, 165], dtype=np.float32)
    c1 = np.array([238, 214, 118], dtype=np.float32)
    c2 = np.array([218, 62, 48], dtype=np.float32)
    low_t = np.clip(t * 2.0, 0.0, 1.0)[..., None]
    hi_t = np.clip((t - 0.5) * 2.0, 0.0, 1.0)[..., None]
    col = np.where(t[..., None] < 0.5, c0 * (1.0 - low_t) + c1 * low_t, c1 * (1.0 - hi_t) + c2 * hi_t)
    heatmap[well_facing] = np.clip(col[well_facing], 0, 255).astype(np.uint8)

    return {
        "normal_med_deg": round(float(np.median(ang_raw)), 2),
        "calibrated_normal_deg": round(float(np.median(ang_cal)), 2),
        "normal_p90_deg": round(float(np.percentile(ang_cal, 90)), 2),
        "normal_bias_deg": round(float(bias_deg), 2),
        "normal_sign": [float(s) for s in signs],
        "valid_pixels": int(well_facing.sum()),
        "bands_deg": bands,
    }, heatmap


# ---------------------------------------------------------------------------
# Axis 3: Calibrated Relative Depth Fidelity + Residual Heatmap
# ---------------------------------------------------------------------------

def measure_depth_fidelity(
    ref_depth_rgb: np.ndarray,
    ren_depth_m: np.ndarray,
    ren_normal_cam: np.ndarray,
    ref_mask: np.ndarray,
    ren_mask: np.ndarray,
    *,
    bottom_crop_frac: float = 1.0,
) -> tuple[dict[str, Any], np.ndarray]:
    """Measure IRLS-calibrated relative depth error (mm) + signed residual heatmap (-10..+10 mm)."""
    h, w = ren_depth_m.shape[:2]
    d_rgb = cv2.resize(ref_depth_rgb, (w, h), interpolation=cv2.INTER_AREA)
    d_obs, is_gray = decode_depth_map(d_rgb, blur_sigma=0.7)

    cut_y = int(round(h * float(bottom_crop_frac)))
    overlap = ref_mask.astype(bool) & ren_mask.astype(bool) & np.isfinite(ren_depth_m)
    if cut_y < h:
        overlap[cut_y:, :] = False
    interior = cv2.erode(overlap.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
    well_facing = interior & (ren_normal_cam[..., 2] > 0.35)

    heatmap = np.full((h, w, 3), [30, 38, 44], dtype=np.uint8)
    heatmap[overlap] = [115, 118, 122]

    if int(well_facing.sum()) < 80:
        return {
            "depth_med_mm": 999.0,
            "depth_p90_mm": 999.0,
            "depth_confidence": 0.0,
            "valid_pixels": int(well_facing.sum()),
        }, heatmap

    z_near = -ren_depth_m[well_facing]  # larger = closer to camera
    a, b, q = calibrate_depth_irls(d_obs[well_facing], z_near, allow_negative_slope=is_gray)
    if q <= 0.01:
        return {
            "depth_med_mm": 999.0,
            "depth_p90_mm": 999.0,
            "depth_confidence": round(float(q), 3),
            "valid_pixels": int(well_facing.sum()),
        }, heatmap

    resid_mm = (z_near - (a * d_obs[well_facing] + b)) * 1000.0
    abs_mm = np.abs(resid_mm)

    # Render signed depth residual heatmap: blue = mesh recessed (-10 mm), neutral = 0 mm, red = mesh protruding (+10 mm)
    full_resid = ((-ren_depth_m) - (a * d_obs + b)) * 1000.0
    s = np.clip(full_resid / 10.0, -1.0, 1.0)
    col = np.zeros((h, w, 3), dtype=np.float32)
    pos = np.clip(s, 0.0, 1.0)[..., None]
    neg = np.clip(-s, 0.0, 1.0)[..., None]
    mid = np.array([225, 228, 230], dtype=np.float32)
    c_pos = np.array([224, 72, 56], dtype=np.float32)
    c_neg = np.array([58, 130, 232], dtype=np.float32)
    col = np.where(s[..., None] >= 0.0, mid * (1.0 - pos) + c_pos * pos, mid * (1.0 - neg) + c_neg * neg)
    heatmap[well_facing] = np.clip(col[well_facing], 0, 255).astype(np.uint8)

    return {
        "depth_med_mm": round(float(np.median(abs_mm)), 2),
        "depth_p90_mm": round(float(np.percentile(abs_mm, 90)), 2),
        "depth_confidence": round(float(q), 3),
        "valid_pixels": int(well_facing.sum()),
    }, heatmap


# ---------------------------------------------------------------------------
# Axis 4: People Specialist Feature & Aperture Lock (Optional, human assets)
# ---------------------------------------------------------------------------

def measure_people_features(
    ref_rgb: np.ndarray,
    clay_rgb: np.ndarray,
    *,
    view_kind: str,
    px_per_mm: float,
    ref_mask: np.ndarray | None = None,
    ren_mask: np.ndarray | None = None,
    glr_preset: str = "vit_large",
) -> dict[str, Any]:
    """Measure GLR 729 facial + ear + eye-aperture + nose + lip fidelity on human views."""
    out: dict[str, Any] = {}
    h, w = clay_rgb.shape[:2]
    ref_rs = cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_AREA)

    if view_kind == "profile":
        rm = ref_mask if ref_mask is not None else np.ones((h, w), dtype=bool)
        gm = ren_mask if ren_mask is not None else np.ones((h, w), dtype=bool)
        out["profile_ear_relief"] = measure_ear_likeness(ref_rs, clay_rgb, rm, gm, view_kind="profile")
        return out

    if view_kind not in ("front", "oblique"):
        return out

    c_ref, s_ref, region_groups = detect_glr_landmarks(ref_rs, preset=glr_preset)
    c_ren, s_ren, _ = detect_glr_landmarks(clay_rgb, preset=glr_preset)
    if c_ref is None or c_ren is None:
        return {"glr_detected": False}

    # Exact pixel-space alignment error in mm (no silent Procrustes hiding scale/shift!)
    diff_mm = (c_ren - c_ref) / max(1e-4, float(px_per_mm))
    dist_mm = np.linalg.norm(diff_mm, axis=1)

    # Also compute Procrustes-aligned shape error (separates pure shape from framing offset)
    c0, c1 = c_ref.mean(axis=0), c_ren.mean(axis=0)
    sc_r = float(np.sqrt(np.mean(np.sum((c_ref - c0) ** 2, axis=1))))
    sc_g = float(np.sqrt(np.mean(np.sum((c_ren - c1) ** 2, axis=1))))
    shape_mm = np.linalg.norm(((c_ren - c1) * (sc_r / max(1e-4, sc_g)) - (c_ref - c0)) / max(1e-4, float(px_per_mm)), axis=1)

    regions: dict[str, float] = {}
    for rname, idxs in (region_groups or {}).items():
        if len(idxs) > 0:
            regions[rname] = round(float(np.median(dist_mm[idxs])), 2)

    # Explicit aperture & width diagnostics from GLR semantic groups (or bounding boxes)
    biases: dict[str, float] = {}
    for gname, label in (("left_eye", "left_eye"), ("right_eye", "right_eye"), ("nose", "nose"), ("lips", "lips"), ("ears", "ears")):
        idxs = (region_groups or {}).get(gname, [])
        if len(idxs) >= 4:
            ref_pts = c_ref[idxs] / max(1e-4, float(px_per_mm))
            ren_pts = c_ren[idxs] / max(1e-4, float(px_per_mm))
            dw = float(np.ptp(ren_pts[:, 0]) - np.ptp(ref_pts[:, 0]))
            dh = float(np.ptp(ren_pts[:, 1]) - np.ptp(ref_pts[:, 1]))
            biases[f"{label}_w_mm"] = round(dw, 2)
            biases[f"{label}_h_mm"] = round(dh, 2)

    out.update(
        {
            "glr_detected": True,
            "glr729_med_mm": round(float(np.median(dist_mm)), 2),
            "glr729_p90_mm": round(float(np.percentile(dist_mm, 90)), 2),
            "glr729_shape_med_mm": round(float(np.median(shape_mm)), 2),
            "regions_mm": regions,
            "aperture_biases_mm": biases,
        }
    )
    return out


# ---------------------------------------------------------------------------
# Axis 6: Scorecard Baseline / Regression Comparison
# ---------------------------------------------------------------------------

def compare_scorecards(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    contour_slack_mm: float = 0.25,
    normal_slack_deg: float = 1.5,
    depth_slack_mm: float = 0.8,
    glr_slack_mm: float = 0.35,
) -> dict[str, Any]:
    """Compare a candidate sculpt scorecard against a frozen baseline (e.g. Dec 18 Mara POC)."""
    deltas: dict[str, Any] = {}
    regressions: list[str] = []

    c_views = candidate.get("views", {})
    b_views = baseline.get("views", {})
    for vname, bv in b_views.items():
        if vname not in c_views:
            continue
        cv = c_views[vname]
        v_delta: dict[str, Any] = {}

        bc = bv.get("contour", {}).get("contour_med_mm")
        cc = cv.get("contour", {}).get("contour_med_mm")
        if bc is not None and cc is not None:
            v_delta["contour_med_mm"] = {"cand": cc, "base": bc, "delta": round(cc - bc, 3)}
            if cc > bc + contour_slack_mm:
                regressions.append(f"{vname}: contour_med_mm {cc:.2f} > base {bc:.2f} + {contour_slack_mm}")

        bn = bv.get("normal", {}).get("calibrated_normal_deg")
        cn = cv.get("normal", {}).get("calibrated_normal_deg")
        if bn is not None and cn is not None:
            v_delta["calibrated_normal_deg"] = {"cand": cn, "base": bn, "delta": round(cn - bn, 2)}
            if cn > bn + normal_slack_deg:
                regressions.append(f"{vname}: calibrated_normal_deg {cn:.2f}° > base {bn:.2f}° + {normal_slack_deg}°")

        bd = bv.get("depth", {}).get("depth_med_mm")
        cd = cv.get("depth", {}).get("depth_med_mm")
        if bd is not None and cd is not None and bd < 100 and cd < 100:
            v_delta["depth_med_mm"] = {"cand": cd, "base": bd, "delta": round(cd - bd, 2)}
            if cd > bd + depth_slack_mm:
                regressions.append(f"{vname}: depth_med_mm {cd:.2f} > base {bd:.2f} + {depth_slack_mm}")

        bg = bv.get("people", {}).get("glr729_med_mm")
        cg = cv.get("people", {}).get("glr729_med_mm")
        if bg is not None and cg is not None:
            v_delta["glr729_med_mm"] = {"cand": cg, "base": bg, "delta": round(cg - bg, 2)}
            if cg > bg + glr_slack_mm:
                regressions.append(f"{vname}: glr729_med_mm {cg:.2f} > base {bg:.2f} + {glr_slack_mm}")

        deltas[vname] = v_delta

    return {
        "passed_vs_baseline": len(regressions) == 0,
        "regressions": regressions,
        "view_deltas": deltas,
    }
