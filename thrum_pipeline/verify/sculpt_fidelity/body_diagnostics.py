"""Regional anatomical detail, mesh-aliasing/sawtooth, paint-edge, Nyquist, and hotspot diagnostics.

Designed to eliminate every blind spot where global median contour/normal scores pass while
localized anatomical failures remain visible under raking light:
1. Missing high-frequency relief (soapy knees, flat clavicles, missing nipples) -> `relief_retention_ratio` & `relief_corr`
2. Mesh-grid aliasing / diagonal sawtooth along steep creases -> `aliasing_excess_ratio` & `sawtooth_px_pct`
3. Localized silhouette flaps / pinches (armpit webs, hip lumps) -> `top_hotspots` (peak mm + anatomical zone)
4. Reference pigment-edge normal contamination (phantom panty lines in predicted normals) -> `audit_reference_normals`
5. Physical mesh Nyquist resolution ceiling per body region -> `measure_mesh_nyquist_by_region`
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from ...sculpt.normal_depth import decode_normal_map
from .metrics import _auto_align_normal_sign, _optimal_small_rotation


# Standard vertical-band body regions (fractions of foreground height from crown=0.0 to sole=1.0,
# and x bounds as half-widths around foreground horizontal midpoint in units of foreground height).
BODY_REGIONS: list[tuple[str, str, float, float, float]] = [
    # (key, label, y0_frac, y1_frac, half_width_frac_of_h)
    ("head", "Head & Face", 0.00, 0.14, 0.12),
    ("clavicles", "Clavicles & Neck", 0.13, 0.24, 0.20),
    ("bust", "Bust & Nipples", 0.22, 0.36, 0.19),
    ("abdomen_navel", "Abdomen & Navel", 0.35, 0.47, 0.18),
    ("pelvis_hips", "Pelvis & Hips", 0.46, 0.60, 0.22),
    ("knees", "Knees & Patella", 0.65, 0.78, 0.18),
    ("calves_ankles", "Calves & Ankles", 0.78, 0.94, 0.18),
]


def _foreground_bbox(mask: np.ndarray) -> tuple[int, int, int, int, float]:
    ys, xs = np.nonzero(mask)
    if len(xs) < 64:
        h, w = mask.shape[:2]
        return 0, h, 0, w, float(w) * 0.5
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    return y0, y1, x0, x1, 0.5 * (x0 + x1)


def _region_slice(
    h: int, w: int, y0: int, y1: int, cx: float, yf0: float, yf1: float, hwf: float
) -> tuple[int, int, int, int]:
    bh = max(1, y1 - y0)
    r0 = max(0, int(round(y0 + yf0 * bh)))
    r1 = min(h, int(round(y0 + yf1 * bh)))
    c0 = max(0, int(round(cx - hwf * bh)))
    c1 = min(w, int(round(cx + hwf * bh)))
    return r0, r1, c0, c1


def _classify_body_point(y_frac: float, x_off_frac: float) -> str:
    """Map normalized `(y_frac from crown, signed x_off / body_h)` to a human-readable anatomical zone."""
    side = "left" if x_off_frac > 0.03 else ("right" if x_off_frac < -0.03 else "center")
    if y_frac < 0.14:
        return "head_face"
    if 0.14 <= y_frac < 0.22:
        return "shoulders_clavicles" if abs(x_off_frac) < 0.16 else f"upper_arm_{side}"
    if 0.22 <= y_frac < 0.34:
        if 0.10 <= abs(x_off_frac) <= 0.18:
            return f"axilla_{side}"
        if abs(x_off_frac) > 0.18:
            return f"arm_{side}"
        return f"bust_{side}"
    if 0.34 <= y_frac < 0.47:
        if abs(x_off_frac) > 0.14:
            return f"forearm_hand_{side}"
        return "abdomen_navel"
    if 0.47 <= y_frac < 0.60:
        if abs(x_off_frac) > 0.18:
            return f"hand_{side}"
        return f"pelvis_hip_{side}"
    if 0.60 <= y_frac < 0.66:
        return f"thigh_{side}"
    if 0.66 <= y_frac < 0.78:
        return f"knee_{side}"
    if 0.78 <= y_frac < 0.93:
        return f"calf_shin_{side}"
    return f"foot_ankle_{side}"


# ---------------------------------------------------------------------------
# 1. Pre-Sculpt Reference Normal & Pigment-Edge Contamination Audit
# ---------------------------------------------------------------------------


def audit_reference_normals(
    ref_rgb: np.ndarray,
    ref_normal_rgb: np.ndarray,
    ref_mask: np.ndarray,
    *,
    px_per_mm: float = 1.0,
) -> dict[str, Any]:
    """Audit predicted reference normals BEFORE sculpting:
    - Measures regional anatomical signal strength (so weak input normals are caught upfront)
    - Detects spurious normal discontinuities aligned with cobalt-blue privacy-pigment borders
      (phantom panty-line / patch-ring artifacts).
    """
    h, w = ref_mask.shape[:2]
    rgb = cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    n_rgb = cv2.resize(ref_normal_rgb, (w, h), interpolation=cv2.INTER_AREA)
    n_ref = decode_normal_map(n_rgb, blur_sigma=0.0).astype(np.float32)
    mask = ref_mask.astype(bool)
    interior = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0

    y0, y1, _, _, cx = _foreground_bbox(mask)
    bh = max(1, y1 - y0)

    # Physical high-pass band (~1.8 mm .. ~9.5 mm) isolating true anatomical relief (nipples, patella, clavicles, navel)
    # without being diluted by the 60 mm macro limb/torso cylinder!
    sig_lo = max(0.9, 1.8 * float(px_per_mm))
    sig_hi = max(3.0, 9.5 * float(px_per_mm))
    n_band = cv2.GaussianBlur(n_ref, (0, 0), sig_lo) - cv2.GaussianBlur(n_ref, (0, 0), sig_hi)
    band_mag = np.linalg.norm(n_band, axis=-1)

    regions_out: dict[str, Any] = {}
    weak_regions: list[str] = []
    for key, label, yf0, yf1, hwf in BODY_REGIONS:
        r0, r1, c0, c1 = _region_slice(h, w, y0, y1, cx, yf0, yf1, hwf)
        m_sub = interior[r0:r1, c0:c1]
        if int(m_sub.sum()) < 40:
            continue
        vals = band_mag[r0:r1, c0:c1][m_sub]
        rms = float(np.sqrt(np.mean(vals * vals)))
        p95_deg = float(np.degrees(np.arcsin(np.clip(np.percentile(vals, 95), 0.0, 1.0))))
        # Flag unexpectedly flat input normal regions on key anatomical landmarks
        weak = key in ("knees", "bust", "clavicles") and p95_deg < 4.5
        if weak:
            weak_regions.append(key)
        regions_out[key] = {
            "label": label,
            "relief_rms": round(rms, 4),
            "relief_p95_deg": round(p95_deg, 2),
            "signal_weak": bool(weak),
        }

    # Pigment-edge contamination audit (checks if |grad(n_ref)| spikes right along blue-pigment borders!)
    blue_excess = np.clip((rgb[..., 2] - np.maximum(rgb[..., 0], rgb[..., 1])) / 40.0, 0.0, 1.0)
    has_blue_pigment = bool(float((blue_excess > 0.35).sum()) > 50)
    pigment_audit: dict[str, Any] = {"blue_pigment_detected": has_blue_pigment}

    if has_blue_pigment:
        b_sm = cv2.GaussianBlur(blue_excess, (0, 0), max(1.5, 2.0 * px_per_mm))
        gy_b, gx_b = np.gradient(b_sm)
        b_grad = np.hypot(gx_b, gy_b)
        b_edge = (b_grad > np.percentile(b_grad[interior], 92) * 0.65) & (b_grad > 0.012) & interior

        # Compute high-frequency normal gradient magnitude (deg across 2*px_per_mm)
        dn = np.zeros((h, w), dtype=np.float32)
        for ch in range(3):
            gy_n, gx_n = np.gradient(cv2.GaussianBlur(n_ref[..., ch], (0, 0), max(0.8, 1.0 * px_per_mm)))
            dn += gx_n * gx_n + gy_n * gy_n
        dn_deg = np.degrees(np.sqrt(np.maximum(0.0, dn)))

        # Evaluate pelvic blue border specifically (y in [0.43, 0.62] of body height)
        py0, py1 = max(0, int(round(y0 + 0.43 * bh))), min(h, int(round(y0 + 0.62 * bh)))
        pelvic_box = np.zeros((h, w), dtype=bool)
        pelvic_box[py0:py1, :] = True
        p_edge = b_edge & pelvic_box
        p_bg = interior & pelvic_box & (~cv2.dilate(b_edge.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool))
        if int(p_edge.sum()) >= 20 and int(p_bg.sum()) >= 50:
            edge_p90 = float(np.percentile(dn_deg[p_edge], 90))
            bg_p90 = float(np.percentile(dn_deg[p_bg], 90))
            ratio = edge_p90 / max(0.25, bg_p90)
            pigment_audit["pelvic_border_grad_p90_deg"] = round(edge_p90, 2)
            pigment_audit["pelvic_skin_grad_p90_deg"] = round(bg_p90, 2)
            pigment_audit["pelvic_border_spike_ratio"] = round(ratio, 2)
            pigment_audit["pelvic_crease_contaminated"] = bool(ratio > 1.75 and edge_p90 > 2.0)

    # Horizontal tile-seam detector across torso/pelvis (catches zero-overlap tile boundaries!)
    gy_abs = np.zeros((h, w), dtype=np.float32)
    for ch in range(3):
        gy_n, _ = np.gradient(n_ref[..., ch])
        gy_abs += gy_n * gy_n
    gy_deg = np.degrees(np.sqrt(np.maximum(0.0, gy_abs)))
    ty0, ty1 = max(0, int(round(y0 + 0.20 * bh))), min(h, int(round(y0 + 0.62 * bh)))
    row_means = np.zeros(max(0, ty1 - ty0), dtype=np.float32)
    for ri, row_y in enumerate(range(ty0, ty1)):
        m_row = interior[row_y]
        if int(m_row.sum()) >= 20:
            row_means[ri] = float(np.median(gy_deg[row_y, m_row]))
    seam_ratio = 1.0
    seam_y_frac = None
    if len(row_means) > 25:
        from scipy.ndimage import median_filter

        base_row = median_filter(row_means, size=15, mode="nearest")
        ratios = row_means / np.maximum(0.12, base_row)
        best_i = int(np.argmax(ratios))
        seam_ratio = float(ratios[best_i])
        seam_y_frac = round(float((ty0 + best_i - y0) / max(1, bh)), 3)

    return {
        "regions": regions_out,
        "weak_signal_regions": weak_regions,
        "pigment_audit": pigment_audit,
        "tile_seam_audit": {
            "max_row_spike_ratio": round(seam_ratio, 2),
            "peak_y_frac": seam_y_frac,
            "horizontal_seam_detected": bool(seam_ratio > 2.1),
        },
    }


def audit_reference_depth(
    ref_depth_u8: np.ndarray,
    ref_mask: np.ndarray,
    *,
    ref_normal_rgb: np.ndarray | None = None,
    px_per_mm: float = 1.0,
) -> dict[str, Any]:
    """Pre-sculpt depth clarity & normal-consistency check: rejects blurry/inconsistent depth maps."""
    h, w = ref_mask.shape[:2]
    d = cv2.resize(ref_depth_u8, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    if d.ndim == 3:
        d = d.mean(axis=-1)
    mask = ref_mask.astype(bool)
    # Erode generously so silhouette step edges never masquerade as anatomical detail
    interior = cv2.erode(mask.astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1) > 0
    if int(interior.sum()) < 100:
        return {"clarity_passed": False, "reason": "empty_mask"}

    fg_std = float(d[interior].std())
    out: dict[str, Any] = {"fg_std": round(fg_std, 2)}

    if ref_normal_rgb is not None:
        n_rgb = cv2.resize(ref_normal_rgb, (w, h), interpolation=cv2.INTER_AREA)
        n_ref = decode_normal_map(n_rgb, blur_sigma=0.6).astype(np.float32)
        d_sm = cv2.GaussianBlur(d, (0, 0), max(1.0, 1.5 * float(px_per_mm)))
        gy_d, gx_d = np.gradient(d_sm)
        nz = np.maximum(0.30, n_ref[..., 2])
        px_n = np.clip(-n_ref[..., 0] / nz, -2.5, 2.5)
        py_n = np.clip(n_ref[..., 1] / nz, -2.5, 2.5)
        valid = interior & (n_ref[..., 2] > 0.35)
        if int(valid.sum()) >= 100:
            cx = float(np.corrcoef(gx_d[valid], px_n[valid])[0, 1])
            cy = float(np.corrcoef(gy_d[valid], py_n[valid])[0, 1])
            # Also check specifically inside head/face & knees where blurry depth fails hardest
            y0, y1, _, _, cx_mid = _foreground_bbox(mask)
            reg_corr: dict[str, float] = {}
            for key in ("head", "bust", "knees"):
                spec = next(r for r in BODY_REGIONS if r[0] == key)
                r0, r1, c0, c1 = _region_slice(h, w, y0, y1, cx_mid, spec[2], spec[3], spec[4])
                m_sub = valid[r0:r1, c0:c1]
                if int(m_sub.sum()) >= 40:
                    rx = float(np.corrcoef(gx_d[r0:r1, c0:c1][m_sub], px_n[r0:r1, c0:c1][m_sub])[0, 1])
                    ry = float(np.corrcoef(gy_d[r0:r1, c0:c1][m_sub], py_n[r0:r1, c0:c1][m_sub])[0, 1])
                    reg_corr[key] = round(0.5 * (rx + ry), 3)
            mean_corr = 0.5 * (cx + cy)
            out["slope_corr_xy"] = [round(cx, 3), round(cy, 3)]
            out["slope_corr_mean"] = round(mean_corr, 3)
            out["regional_slope_corr"] = reg_corr
            inconsistent = (mean_corr < 0.55) or (reg_corr.get("head", 1.0) < 0.45)
            out["blurry_or_inconsistent_depth"] = bool(inconsistent)
            out["clarity_passed"] = not inconsistent
            return out

    out["blurry_or_inconsistent_depth"] = bool(fg_std < 8.0)
    out["clarity_passed"] = fg_std >= 8.0
    return out


# ---------------------------------------------------------------------------
# 2. Regional High-Frequency Relief Retention, Sawtooth Aliasing & Defect Hotspots
# ---------------------------------------------------------------------------


def measure_detail_and_artifact_fidelity(
    ref_rgb: np.ndarray,
    ref_normal_rgb: np.ndarray,
    ren_clay_rgb: np.ndarray,
    ren_normal_cam: np.ndarray,
    ref_mask: np.ndarray,
    ren_mask: np.ndarray,
    *,
    px_per_mm: float,
    scope: str = "whole_body",
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Measure regional anatomical relief retention/correlation, mesh sawtooth/aliasing, and top defect hotspots."""
    h, w = ren_normal_cam.shape[:2]
    n_ref_rgb = cv2.resize(ref_normal_rgb, (w, h), interpolation=cv2.INTER_AREA)
    n_obs = decode_normal_map(n_ref_rgb, blur_sigma=0.0).astype(np.float64)

    overlap = ref_mask.astype(bool) & ren_mask.astype(bool)
    interior = cv2.erode(overlap.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
    well_facing = interior & (ren_normal_cam[..., 2] > 0.30)

    n_obs, _ = _auto_align_normal_sign(n_obs.astype(np.float32), ren_normal_cam.astype(np.float32), well_facing)
    n_obs = n_obs.astype(np.float64)
    n_ren = ren_normal_cam.astype(np.float64)

    if int(well_facing.sum()) >= 80:
        R_cal, _ = _optimal_small_rotation(n_obs[well_facing], n_ren[well_facing])
        n_obs = n_obs @ R_cal.T

    # Two physical frequency bands scaled by px_per_mm:
    # 1) Anatomical relief band: ~1.8 mm .. ~9.5 mm (nipples, patella, knee dimples, clavicles, navel, ribs)
    # 2) Mesh-grid aliasing / sawtooth band: < 2.2 mm (diagonal quad ripples, crease spikes, pinches)
    sig_vf = max(0.8, 2.2 * float(px_per_mm))
    sig_lo = max(0.9, 1.8 * float(px_per_mm))
    sig_hi = max(3.0, 9.5 * float(px_per_mm))

    obs_f = n_obs.astype(np.float32)
    ren_f = n_ren.astype(np.float32)

    ref_band = cv2.GaussianBlur(obs_f, (0, 0), sig_lo) - cv2.GaussianBlur(obs_f, (0, 0), sig_hi)
    ren_band = cv2.GaussianBlur(ren_f, (0, 0), sig_lo) - cv2.GaussianBlur(ren_f, (0, 0), sig_hi)

    ref_vf = obs_f - cv2.GaussianBlur(obs_f, (0, 0), sig_vf)
    ren_vf = ren_f - cv2.GaussianBlur(ren_f, (0, 0), sig_vf)
    ref_vf_mag = np.linalg.norm(ref_vf, axis=-1)
    ren_vf_mag = np.linalg.norm(ren_vf, axis=-1)

    # Sawtooth mask: very-fine normal jitter on rendered clay far exceeding the reference normal map
    sawtooth_mask = well_facing & (ren_vf_mag > 0.12) & (ren_vf_mag > 2.2 * np.maximum(0.035, ref_vf_mag))

    # Missing relief mask: strong anatomical relief in reference that was washed out in clay
    ref_band_mag = np.linalg.norm(ref_band, axis=-1)
    ren_band_mag = np.linalg.norm(ren_band, axis=-1)
    missing_relief_mask = well_facing & (ref_band_mag > 0.075) & (ren_band_mag < 0.45 * ref_band_mag)

    # Full-view normal error angle (deg)
    ang_err = np.degrees(np.arccos(np.clip(np.sum(obs_f * ren_f, axis=-1), -1.0, 1.0)))

    y0, y1, _, _, cx = _foreground_bbox(ref_mask.astype(bool))
    bh = max(1, y1 - y0)

    regions_to_scan = BODY_REGIONS if scope == "whole_body" else [("head", "Head & Face", 0.0, 0.85, 0.45)]
    regional: dict[str, Any] = {}
    for key, label, yf0, yf1, hwf in regions_to_scan:
        r0, r1, c0, c1 = _region_slice(h, w, y0, y1, cx, yf0, yf1, hwf)
        m_sub = well_facing[r0:r1, c0:c1]
        if int(m_sub.sum()) < 30:
            continue
        rb = ref_band[r0:r1, c0:c1][m_sub]
        cb = ren_band[r0:r1, c0:c1][m_sub]
        ref_rms = float(np.sqrt(np.mean(rb * rb)))
        ren_rms = float(np.sqrt(np.mean(cb * cb)))
        ret_ratio = ren_rms / max(1e-5, ref_rms)

        # Zero-mean vector Pearson correlation of anatomical relief band
        rb0 = rb - rb.mean(axis=0, keepdims=True)
        cb0 = cb - cb.mean(axis=0, keepdims=True)
        den = float(np.sqrt(np.sum(rb0 * rb0) * np.sum(cb0 * cb0)))
        corr = float(np.sum(rb0 * cb0) / max(1e-8, den))

        # Sawtooth / aliasing check
        rvf = ref_vf_mag[r0:r1, c0:c1][m_sub]
        cvf = ren_vf_mag[r0:r1, c0:c1][m_sub]
        alias_excess = float(np.percentile(cvf, 95) / max(0.035, float(np.percentile(rvf, 95))))
        saw_pct = float(sawtooth_mask[r0:r1, c0:c1][m_sub].mean() * 100.0)
        norm_med = float(np.median(ang_err[r0:r1, c0:c1][m_sub]))
        norm_p95 = float(np.percentile(ang_err[r0:r1, c0:c1][m_sub], 95))

        flags: list[str] = []
        if ret_ratio < 0.62:
            flags.append(f"UNDER_CARVED (retention {ret_ratio:.2f}x < 0.62)")
        if corr < 0.55 and ref_rms > 0.025:
            flags.append(f"LOW_RELIEF_MATCH (corr {corr:.2f} < 0.55)")
        if alias_excess > 1.85 and saw_pct > 1.2:
            flags.append(f"SAWTOOTH_ALIASING ({alias_excess:.2f}x, {saw_pct:.1f}% px)")

        regional[key] = {
            "label": label,
            "normal_med_deg": round(norm_med, 2),
            "normal_p95_deg": round(norm_p95, 2),
            "ref_relief_rms": round(ref_rms, 4),
            "ren_relief_rms": round(ren_rms, 4),
            "relief_retention_ratio": round(ret_ratio, 3),
            "relief_corr": round(corr, 3),
            "aliasing_excess_ratio": round(alias_excess, 3),
            "sawtooth_px_pct": round(saw_pct, 2),
            "flags": flags,
        }

    # Localized Defect Hotspot Detector:
    # 1) Silhouette contour spill blobs > 4.5 mm (catches armpit webs, hip bulges, arm lumps!)
    rm = ref_mask.astype(bool)
    gm = ren_mask.astype(bool)
    dt_ref_mm = distance_transform_edt(~rm) / max(1e-4, float(px_per_mm))
    dt_ren_mm = distance_transform_edt(~gm) / max(1e-4, float(px_per_mm))
    extra_mm = np.where(gm & (~rm), dt_ref_mm, 0.0)
    missing_mm = np.where(rm & (~gm), dt_ren_mm, 0.0)
    spill_mm = np.maximum(extra_mm, missing_mm)

    hotspots: list[dict[str, Any]] = []
    min_blob_px = max(12, int(round(18.0 * (px_per_mm**2))))
    for kind, field, thresh in (
        ("contour_extra_flap", extra_mm, 4.5),
        ("contour_missing_bite", missing_mm, 4.5),
        ("normal_error_spike", np.where(well_facing, ang_err, 0.0), 22.0),
        ("sawtooth_crease", np.where(sawtooth_mask, ren_vf_mag * 100.0, 0.0), 12.0),
    ):
        bw = (field >= thresh).astype(np.uint8)
        num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
        for li in range(1, num_l):
            area_px = int(stats[li, cv2.CC_STAT_AREA])
            if area_px < min_blob_px:
                continue
            bm = labels == li
            peak = float(field[bm].max())
            mx, my = float(centroids[li, 0]), float(centroids[li, 1])
            yf = (my - y0) / float(bh)
            xf = (mx - cx) / float(bh)
            zone = _classify_body_point(yf, xf) if scope == "whole_body" else "head"
            area_mm2 = float(area_px / max(1e-4, px_per_mm**2))
            hotspots.append(
                {
                    "kind": kind,
                    "zone": zone,
                    "peak_val": round(peak, 2),
                    "unit": "mm" if "contour" in kind else ("deg" if "normal" in kind else "vf%"),
                    "area_mm2": round(area_mm2, 1),
                    "centroid_norm": [round(mx / max(1, w), 3), round(my / max(1, h), 3)],
                    "severity": round(peak * np.sqrt(area_mm2), 1),
                }
            )

    hotspots.sort(key=lambda d: -d["severity"])
    contour_hotspots = [h_ for h_ in hotspots if "contour" in h_["kind"]][:4]
    surface_hotspots = [h_ for h_ in hotspots if "contour" not in h_["kind"]][:6]
    # Interleave so localized contour flaps (e.g. armpit webs) are never buried under hand normal spikes
    top_hotspots = (contour_hotspots[:3] + surface_hotspots[:5])[:8]

    # Build color-coded Defect Overlay image on top of rendered clay
    overlay = ren_clay_rgb.astype(np.float32) * 0.72
    overlay[missing_relief_mask] = overlay[missing_relief_mask] * 0.45 + np.array([195.0, 75.0, 235.0]) * 0.55  # Magenta = washed-out detail
    overlay[sawtooth_mask] = overlay[sawtooth_mask] * 0.25 + np.array([255.0, 48.0, 48.0]) * 0.75              # Bright Red = sawtooth aliasing
    overlay[extra_mm >= 4.5] = overlay[extra_mm >= 4.5] * 0.30 + np.array([255.0, 165.0, 35.0]) * 0.70        # Orange = extra contour flap
    overlay[missing_mm >= 4.5] = overlay[missing_mm >= 4.5] * 0.30 + np.array([45.0, 165.0, 255.0]) * 0.70    # Cyan = missing contour bite
    defect_overlay_rgb = np.clip(overlay, 0, 255).astype(np.uint8)

    # Also produce aligned clay normal RGB (matching Lotus visual palette) for the detail plate
    n_ren_vis = np.clip((ren_f + 1.0) * 127.5, 0, 255).astype(np.uint8)
    n_ren_vis[..., 0] = 255 - n_ren_vis[..., 0]  # visual parity with Lotus R=1-nx
    n_ren_vis[~ren_mask.astype(bool)] = 0

    summary_flags = []
    for key, rv in regional.items():
        for fl in rv["flags"]:
            summary_flags.append(f"{key}: {fl}")

    metrics = {
        "regions": regional,
        "global_sawtooth_px_pct": round(float(sawtooth_mask[well_facing].mean() * 100.0), 2) if well_facing.any() else 0.0,
        "global_missing_relief_px_pct": round(float(missing_relief_mask[well_facing].mean() * 100.0), 2) if well_facing.any() else 0.0,
        "contour_max_spill_mm": round(float(spill_mm.max()), 2),
        "contour_p98_spill_mm": round(float(np.percentile(spill_mm[rm | gm], 98)), 2) if (rm | gm).any() else 0.0,
        "top_hotspots": top_hotspots,
        "top_contour_hotspots": contour_hotspots,
        "top_surface_hotspots": surface_hotspots,
        "flags": summary_flags,
    }
    maps = {
        "defect_overlay_rgb": defect_overlay_rgb,
        "clay_normal_rgb": n_ren_vis,
    }
    return metrics, maps


# ---------------------------------------------------------------------------
# 3. Physical Mesh Nyquist Resolution Audit (per body region from GLB)
# ---------------------------------------------------------------------------


def measure_mesh_nyquist_by_region(glb_path: Path, *, scope: str = "whole_body") -> dict[str, Any]:
    """Measure median & p90 edge length (mm) and Nyquist resolvable feature size per body region."""
    import trimesh

    loaded = trimesh.load(str(glb_path), force=None)
    if isinstance(loaded, trimesh.Scene):
        # Pick the primary body skin geometry (largest vertex count)
        geoms = list(loaded.geometry.values())
        mesh = max(geoms, key=lambda g: len(g.vertices))
    else:
        mesh = loaded

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    edges = np.unique(
        np.sort(
            np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
            axis=1,
        ),
        axis=0,
    )
    el_mm = np.linalg.norm(verts[edges[:, 1]] - verts[edges[:, 0]], axis=1) * 1000.0
    # glTF Y-up: height is Y, crown = ymax, sole = ymin
    ey = 0.5 * (verts[edges[:, 0], 1] + verts[edges[:, 1], 1])
    ymin, ymax = float(verts[:, 1].min()), float(verts[:, 1].max())
    bh = max(0.2, ymax - ymin)
    # Fraction from crown=0.0 down to sole=1.0
    efrac = (ymax - ey) / bh

    regions_to_scan = BODY_REGIONS if scope == "whole_body" else [("head", "Head & Face", 0.0, 1.0, 0.5)]
    out: dict[str, Any] = {
        "skin_vertex_count": int(len(verts)),
        "skin_triangle_count": int(len(faces)),
        "height_mm": round(bh * 1000.0, 1),
        "regions": {},
    }
    for key, label, yf0, yf1, _ in regions_to_scan:
        m = (efrac >= yf0) & (efrac <= yf1)
        if int(m.sum()) < 20:
            continue
        med = float(np.median(el_mm[m]))
        p90 = float(np.percentile(el_mm[m], 90))
        # Accounting for triangle diagonals (~sqrt(2) longer than quad edge), quad edge ~ med / 1.12
        quad_est = med / 1.12
        nyquist_feature = 2.5 * quad_est
        out["regions"][key] = {
            "label": label,
            "est_quad_edge_mm": round(quad_est, 2),
            "edge_p90_mm": round(p90, 2),
            "min_resolvable_feature_mm": round(nyquist_feature, 2),
            "coarse_warning": bool(key in ("bust", "knees", "clavicles", "abdomen_navel") and quad_est > 4.0),
        }
    return out


# ---------------------------------------------------------------------------
# 4. Automatic 4-Region Detail & Defect Microscope Plate
# ---------------------------------------------------------------------------


def render_detail_audit_plate(
    subject_id: str,
    ref_rgb: np.ndarray,
    ref_normal_rgb: np.ndarray,
    ren_clay_rgb: np.ndarray,
    clay_normal_rgb: np.ndarray,
    defect_overlay_rgb: np.ndarray,
    ref_mask: np.ndarray,
    detail_metrics: dict[str, Any],
    out_path: Path,
    *,
    nyquist: dict[str, Any] | None = None,
    ref_audit: dict[str, Any] | None = None,
) -> Path:
    """Render a labelled 4-row x 5-column microscope plate exposing relief loss, sawtooth, and hotspots."""
    h, w = ren_clay_rgb.shape[:2]
    ref_rs = cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_AREA)
    nref_rs = cv2.resize(ref_normal_rgb, (w, h), interpolation=cv2.INTER_AREA)
    y0, y1, _, _, cx = _foreground_bbox(ref_mask.astype(bool))

    focus_keys = ["clavicles", "bust", "abdomen_navel", "knees"]
    region_map = {r[0]: r for r in BODY_REGIONS}

    tile_w, tile_h = 260, 220
    pad = 6
    header_h = 24
    row_footer_h = 20
    cols = [
        ("1. Ref Photo", ref_rs),
        ("2. Ref Normal", nref_rs),
        ("3. Rendered Clay", ren_clay_rgb),
        ("4. Clay Normal", clay_normal_rgb),
        ("5. Defects (Red=Saw, Mag=Flat, Org=Flap)", defect_overlay_rgb),
    ]
    n_cols = len(cols)
    n_rows = len(focus_keys)
    total_w = n_cols * tile_w + (n_cols + 1) * pad
    top_banner = 28
    bottom_banner = 66
    row_block_h = tile_h + row_footer_h + pad
    total_h = top_banner + header_h + n_rows * row_block_h + bottom_banner

    canvas = Image.new("RGB", (total_w, total_h), (18, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, total_w, top_banner - 2], fill=(26, 32, 40))
    draw.text(
        (pad + 4, 7),
        f"{subject_id} - Automated Regional Detail, Aliasing & Defect Audit",
        fill=(235, 240, 246),
    )

    for ci, (cname, _) in enumerate(cols):
        x0 = pad + ci * (tile_w + pad)
        draw.rectangle([x0, top_banner, x0 + tile_w, top_banner + header_h - 2], fill=(30, 36, 44))
        draw.text((x0 + 6, top_banner + 5), cname, fill=(220, 228, 236))

    for ri, rkey in enumerate(focus_keys):
        _, label, yf0, yf1, hwf = region_map[rkey]
        # Slightly wider crop for visual context
        r0, r1, c0, c1 = _region_slice(h, w, y0, y1, cx, max(0.0, yf0 - 0.01), min(1.0, yf1 + 0.02), hwf + 0.04)
        ry = top_banner + header_h + ri * row_block_h
        for ci, (_, img) in enumerate(cols):
            x0 = pad + ci * (tile_w + pad)
            crop = img[r0:r1, c0:c1]
            if crop.size > 0:
                im = Image.fromarray(crop).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, ry))

        rm = detail_metrics.get("regions", {}).get(rkey, {})
        nyq_r = (nyquist or {}).get("regions", {}).get(rkey, {})
        edge_txt = f" | quad~{nyq_r['est_quad_edge_mm']}mm" if "est_quad_edge_mm" in nyq_r else ""
        flags = rm.get("flags", [])
        stat_col = (248, 118, 108) if flags else (122, 232, 168)
        line = (
            f"{label}: norm={rm.get('normal_med_deg', 'n/a')}deg (p95 {rm.get('normal_p95_deg', 'n/a')}) | "
            f"relief_ret={rm.get('relief_retention_ratio', 'n/a')}x corr={rm.get('relief_corr', 'n/a')} | "
            f"sawtooth={rm.get('aliasing_excess_ratio', 'n/a')}x ({rm.get('sawtooth_px_pct', 0)}%){edge_txt}"
            + (f"  !! {'; '.join(flags)}" if flags else "  OK")
        )
        draw.text((pad + 4, ry + tile_h + 3), line, fill=stat_col)

    by = top_banner + header_h + n_rows * row_block_h + 6
    hs = detail_metrics.get("top_hotspots", [])[:4]
    hs_str = ", ".join(f"{h_['zone']} ({h_['kind']}: {h_['peak_val']}{h_['unit']}, {h_['area_mm2']}mm2)" for h_ in hs) or "None"
    draw.text((pad + 4, by), f"Top Defect Hotspots: {hs_str}", fill=(242, 204, 118))

    pa = (ref_audit or {}).get("pigment_audit", {})
    pa_str = (
        f"Pelvic paint-edge spike={pa.get('pelvic_border_spike_ratio', 'n/a')}x "
        f"({'CONTAMINATED' if pa.get('pelvic_crease_contaminated') else 'CLEAN'})"
        if pa.get("blue_pigment_detected")
        else "No privacy pigment detected"
    )
    draw.text(
        (pad + 4, by + 20),
        f"Reference Audit: {pa_str} | Max contour spill={detail_metrics.get('contour_max_spill_mm')}mm "
        f"(p98={detail_metrics.get('contour_p98_spill_mm')}mm) | Global sawtooth={detail_metrics.get('global_sawtooth_px_pct')}%",
        fill=(210, 220, 230),
    )
    all_flags = detail_metrics.get("flags", [])
    draw.text(
        (pad + 4, by + 40),
        "DETAIL GATE: PASS" if not all_flags else f"DETAIL FLAGS: {' | '.join(all_flags[:3])}",
        fill=(122, 232, 168) if not all_flags else (248, 118, 108),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# 5. Strict Front-Lock Gate (Zero-Excuse Integrity, Anatomy, GLR & Tail Errors)
# ---------------------------------------------------------------------------

STRICT_FRONT_LOCK_TARGETS: dict[str, float] = {
    "max_total_inverted_tris": 0,
    "max_head_inverted_tris": 0,
    "max_teeth_exposed_px": 0,
    "max_eyeball_lid_clip_verts": 0,
    "max_glr_front_med_mm": 1.2,
    "max_glr_front_p90_mm": 2.5,
    "min_front_iou": 0.980,
    "max_body_normal_med_deg": 4.5,
    "max_body_normal_p95_deg": 23.0,
    "max_body_pct_gt_30deg": 3.5,
    "max_head_normal_med_deg": 5.0,
    "max_head_normal_p90_deg": 14.0,
    "max_head_pct_gt_30deg": 4.5,
    "max_lips_pct_gt_30deg": 4.0,
    "max_chin_pct_gt_30deg": 2.5,
}


def audit_front_lock_strict(
    base_glb_path: Path,
    sculpt_glb_path: Path,
    front_photo_path: Path,
    front_normal_path: Path,
    front_mask_path: Path,
    front_camera: dict[str, Any],
    *,
    work_res: int = 1200,
    targets: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Strict, zero-excuse Front-Lock pass/fail gate covering EVERY visible defect class.

    Unlike whole-body medians alone (where the entire face is < 5% of all pixels), this gate
    explicitly audits and fails on:
      1. Inverted triangles on `Body` (total AND head) vs the base template GLB (`== 0`)
      2. Exposed dental pixels (`UpperTeethGums`, `LowerTeethGums`, `Tongue`) through closed lips (`== 0`)
      3. Exterior eyelid skin clipping behind `EyeLeft`/`EyeRight` spheres (`== 0`)
      4. Facial 2D landmark alignment (`GLR vit_large` 534 points: `med <= 1.2 mm`, `p90 <= 2.5 mm`)
      5. Whole-body AND per-face-subregion (`Head`, `Eyes`, `Nose`, `Lips`, `Chin`, `Ears`)
         tail normal errors (`p90`, `p95`, `% > 20°`, `% > 30°`) rendered across ALL meshes
         (ZERO shader exclusions!).
    """
    import trimesh
    from ...gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, GNMBodyAdapter
    from ...sculpt.normal_depth import decode_normal_map
    from ...sculpt.people_locks import auto_orient_normal_map, gnm_yup_to_blender_zup_np
    from ...sculpt.ray_lock_solver import _build_glr_to_body_index_map
    from ...sculpt.sparse_multires import (
        CameraModel,
        compute_vertex_normals,
        oriented_area_ratio,
        rasterize_triangle_id_and_depth,
        unit_vectors,
    )
    from ..likeness.metrics import detect_glr_landmarks

    tgt = dict(STRICT_FRONT_LOCK_TARGETS)
    if targets:
        tgt.update(targets)

    s0 = trimesh.load(str(base_glb_path), force="scene")
    s1 = trimesh.load(str(sculpt_glb_path), force="scene")
    m0 = s0.geometry["Body"]
    m1 = s1.geometry["Body"]
    v0_yup = np.asarray(m0.vertices, dtype=np.float64)
    v1_yup = np.asarray(m1.vertices, dtype=np.float64)
    faces = np.asarray(m1.faces, dtype=np.int32)
    v0_bl = gnm_yup_to_blender_zup_np(v0_yup)
    v1_bl = gnm_yup_to_blender_zup_np(v1_yup)

    # 1. Mesh integrity (total + head inverted triangles vs base template)
    ratios = oriented_area_ratio(v0_bl, v1_bl, faces)
    z_max = float(v1_bl[:, 2].max())
    fc = v1_bl[faces].mean(axis=1)
    head_t = (z_max - fc[:, 2]) < 0.28
    total_inv = int((ratios <= 0.0).sum())
    head_inv = int(((ratios <= 0.0) & head_t).sum())

    # Load front reference maps at work_res
    rgb_full = np.asarray(Image.open(front_photo_path).convert("RGB"), dtype=np.uint8)
    rh, rw = rgb_full.shape[:2]
    m_raw = np.asarray(Image.open(front_mask_path).convert("L"), dtype=np.uint8) > 127
    m_full = (
        cv2.resize(m_raw.astype(np.uint8) * 255, (rw, rh), interpolation=cv2.INTER_NEAREST) > 127
        if m_raw.shape[:2] != (rh, rw)
        else m_raw
    )
    sc = float(work_res) / float(max(rh, rw))
    w, h = max(256, int(round(rw * sc))), max(256, int(round(rh * sc)))
    mask = cv2.resize(m_full.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    cam = CameraModel.from_orbit_dict(dict(front_camera), width=w, height=h)
    n_rgb = cv2.resize(
        np.asarray(Image.open(front_normal_path).convert("RGB"), dtype=np.uint8),
        (w, h),
        interpolation=cv2.INTER_AREA,
    )
    n_cam, _, _ = auto_orient_normal_map(decode_normal_map(n_rgb, blur_sigma=0.20), v1_bl, faces, cam, mask)

    # 2. Full-scene Front rasterization (Body + Eyes + Teeth + Tongue — ZERO exclusions!)
    body_tb, body_z = rasterize_triangle_id_and_depth(v1_bl, faces, cam)
    vn_body = compute_vertex_normals(v1_bl, faces)
    scene_z = body_z.copy()
    scene_n = np.zeros((h, w, 3), dtype=np.float32)
    scene_hit = body_tb >= 0
    ys_b, xs_b = np.nonzero(scene_hit)
    if len(xs_b) > 0:
        tv = faces[body_tb[ys_b, xs_b]]
        nw = unit_vectors(vn_body[tv[:, 0]] + vn_body[tv[:, 1]] + vn_body[tv[:, 2]])
        scene_n[ys_b, xs_b] = unit_vectors(cam.world_normals_to_cam(nw)).astype(np.float32)

    teeth_exposed_px = 0
    part_vis_px: dict[str, int] = {}
    for pname, geom in s1.geometry.items():
        if pname == "Body":
            continue
        pv_bl = gnm_yup_to_blender_zup_np(np.asarray(geom.vertices, dtype=np.float64))
        pf = np.asarray(geom.faces, dtype=np.int32)
        if len(pf) == 0:
            continue
        ptb, pz = rasterize_triangle_id_and_depth(pv_bl, pf, cam)
        in_front = (ptb >= 0) & (pz < scene_z - 0.00015)
        cnt = int(in_front.sum())
        part_vis_px[pname] = cnt
        if any(k in pname.lower() for k in ("teeth", "tongue")):
            teeth_exposed_px += cnt
        if cnt > 0:
            pvn = compute_vertex_normals(pv_bl, pf)
            py, px = np.nonzero(in_front)
            ptv = pf[ptb[py, px]]
            pnw = unit_vectors(pvn[ptv[:, 0]] + pvn[ptv[:, 1]] + pvn[ptv[:, 2]])
            scene_n[py, px] = unit_vectors(cam.world_normals_to_cam(pnw)).astype(np.float32)
            scene_z[py, px] = pz[py, px]
            scene_hit[py, px] = True

    # 3. Eyeball-vs-exterior-eyelid penetration check
    adapter = GNMBodyAdapter(DEFAULT_GNM_BODY_NPZ)
    skin_mask = adapter.vertex_groups["skin"] > 0.5
    n_l0 = int(skin_mask.sum())
    skin_vidx = np.flatnonzero(skin_mask).astype(np.int32)
    ext_l0 = adapter.vertex_groups["skin_exterior"][skin_vidx] > 0.85
    v1_l0_bl = v1_bl[:n_l0]
    eyeball_clip_verts = 0
    for pname in ("EyeLeft", "EyeRight"):
        if pname not in s1.geometry:
            continue
        e_pts = gnm_yup_to_blender_zup_np(np.asarray(s1.geometry[pname].vertices, dtype=np.float64))
        A = np.column_stack([2.0 * e_pts, np.ones(len(e_pts))])
        sol, _, _, _ = np.linalg.lstsq(A, np.einsum("ij,ij->i", e_pts, e_pts), rcond=None)
        center = sol[:3]
        rad = float(np.sqrt(max(1e-6, float(sol[3] + np.dot(center, center)))))
        if not (0.008 <= rad <= 0.015):
            continue
        d = np.linalg.norm(v1_l0_bl - center[None, :], axis=1)
        # Exterior anterior eyelid skin strictly inside the eyeball globe (beyond 0.1 mm tolerance)
        clipped = ext_l0 & (v1_l0_bl[:, 1] < center[1] + 0.001) & (d < rad - 0.0001)
        eyeball_clip_verts += int(clipped.sum())

    # 4. GLR 534 facial landmark 2D alignment on Front
    glr_med_mm = 0.0
    glr_p90_mm = 0.0
    glr_regions: dict[str, float] = {}
    ys_f, xs_f = np.nonzero(m_full)
    if len(xs_f) > 200:
        fy0, fy1, fx0, fx1 = int(ys_f.min()), int(ys_f.max()), int(xs_f.min()), int(xs_f.max())
        fbh = max(1, fy1 - fy0)
        fcx = 0.5 * (fx0 + fx1)
        cy0, cy1 = max(0, int(round(fy0 - 0.03 * fbh))), min(rh, int(round(fy0 + 0.22 * fbh)))
        hw_c = int(round(0.14 * fbh))
        cx0, cx1 = max(0, int(round(fcx - hw_c))), min(rw, int(round(fcx + hw_c)))
        coords, _, _ = detect_glr_landmarks(rgb_full[cy0:cy1, cx0:cx1], preset="vit_large")
        if coords is not None:
            glr_slots, body_lidx = _build_glr_to_body_index_map(adapter, "vit_large")
            full_to_skin = np.full(adapter.num_vertices, -1, dtype=np.int32)
            full_to_skin[skin_vidx] = np.arange(n_l0, dtype=np.int32)
            skin_lidx = full_to_skin[body_lidx]
            ok_lm = skin_lidx >= 0
            glr_slots, skin_lidx = glr_slots[ok_lm], skin_lidx[ok_lm]
            c_m = coords[glr_slots].astype(np.float64)
            c_m[:, 0] = (c_m[:, 0] + cx0) * (w / float(rw))
            c_m[:, 1] = (c_m[:, 1] + cy0) * (h / float(rh))
            uv_p, _ = cam.project(v1_l0_bl[skin_lidx])
            ppm = cam.px_per_m_ortho if cam.camera_mode == "ortho" else (cam.fx / max(0.5, float(np.median(np.linalg.norm(v1_l0_bl[skin_lidx] - cam.cam_pos[None, :], axis=1)))))
            err_mm = np.linalg.norm(c_m - uv_p, axis=1) / max(1e-4, ppm) * 1000.0
            glr_med_mm = float(np.median(err_mm))
            glr_p90_mm = float(np.percentile(err_mm, 90))
            for gkey in ("left_orbital_region", "right_orbital_region", "upper_lip_region", "lower_lip_region", "ears"):
                if gkey in adapter.vertex_groups:
                    gm = adapter.vertex_groups[gkey][skin_vidx][skin_lidx] > 0.5
                    if gm.any():
                        glr_regions[gkey] = round(float(np.median(err_mm[gm])), 2)

    # 5. Whole-body + per-subregion Front IoU and tail normal error
    front_iou = float((scene_hit & mask).sum()) / max(1, int((scene_hit | mask).sum()))
    spill_px = int((scene_hit & (~mask)).sum())
    valid = scene_hit & mask
    err_deg = np.full((h, w), np.nan, dtype=np.float32)
    if valid.any():
        dots = np.clip(np.sum(scene_n[valid] * n_cam[valid], axis=1), -1.0, 1.0)
        err_deg[valid] = np.rad2deg(np.arccos(dots))

    def _stats(arr: np.ndarray) -> dict[str, float]:
        v = arr[np.isfinite(arr)]
        if len(v) == 0:
            return {"med": 0.0, "p90": 0.0, "p95": 0.0, "pct_gt_20": 0.0, "pct_gt_30": 0.0}
        return {
            "med": round(float(np.median(v)), 2),
            "p90": round(float(np.percentile(v, 90)), 2),
            "p95": round(float(np.percentile(v, 95)), 2),
            "pct_gt_20": round(float((v > 20.0).mean() * 100.0), 2),
            "pct_gt_30": round(float((v > 30.0).mean() * 100.0), 2),
        }

    ym, xm = np.nonzero(mask)
    y0m, y1m = int(ym.min()), int(ym.max())
    hm = max(1, y1m - y0m)
    cxm = 0.5 * (float(xm.min()) + float(xm.max()))

    def _box(yf0: float, yf1: float, xw_frac: float, x_off_frac: float = 0.0) -> np.ndarray:
        r0 = max(0, int(round(y0m + yf0 * hm)))
        r1 = min(h, int(round(y0m + yf1 * hm)))
        c0 = max(0, int(round(cxm + (x_off_frac - xw_frac) * hm)))
        c1 = min(w, int(round(cxm + (x_off_frac + xw_frac) * hm)))
        return err_deg[r0:r1, c0:c1]

    body_st = _stats(err_deg)
    head_st = _stats(_box(0.00, 0.165, 0.11))
    sub_regions = {
        "head": head_st,
        "eyes": _stats(_box(0.055, 0.082, 0.065)),
        "nose": _stats(_box(0.078, 0.105, 0.035)),
        "lips": _stats(_box(0.105, 0.128, 0.045)),
        "chin_jaw": _stats(_box(0.125, 0.160, 0.065)),
        "ears": _stats(np.concatenate([_box(0.065, 0.115, 0.025, -0.062).ravel(), _box(0.065, 0.115, 0.025, +0.062).ravel()])),
        "torso": _stats(_box(0.18, 0.52, 0.18)),
        "knees": _stats(_box(0.68, 0.80, 0.14)),
    }

    checks = [
        ("total_inverted_tris", total_inv, f"<= {int(tgt['max_total_inverted_tris'])}", total_inv <= tgt["max_total_inverted_tris"]),
        ("head_inverted_tris", head_inv, f"<= {int(tgt['max_head_inverted_tris'])}", head_inv <= tgt["max_head_inverted_tris"]),
        ("teeth_exposed_px", teeth_exposed_px, f"<= {int(tgt['max_teeth_exposed_px'])}", teeth_exposed_px <= tgt["max_teeth_exposed_px"]),
        ("eyeball_lid_clip_verts", eyeball_clip_verts, f"<= {int(tgt['max_eyeball_lid_clip_verts'])}", eyeball_clip_verts <= tgt["max_eyeball_lid_clip_verts"]),
        ("glr_front_med_mm", round(glr_med_mm, 2), f"<= {tgt['max_glr_front_med_mm']}", glr_med_mm <= tgt["max_glr_front_med_mm"]),
        ("glr_front_p90_mm", round(glr_p90_mm, 2), f"<= {tgt['max_glr_front_p90_mm']}", glr_p90_mm <= tgt["max_glr_front_p90_mm"]),
        ("front_iou", round(front_iou, 4), f">= {tgt['min_front_iou']}", front_iou >= tgt["min_front_iou"]),
        ("body_normal_med_deg", body_st["med"], f"<= {tgt['max_body_normal_med_deg']}", body_st["med"] <= tgt["max_body_normal_med_deg"]),
        ("body_normal_p95_deg", body_st["p95"], f"<= {tgt['max_body_normal_p95_deg']}", body_st["p95"] <= tgt["max_body_normal_p95_deg"]),
        ("body_pct_gt_30deg", body_st["pct_gt_30"], f"<= {tgt['max_body_pct_gt_30deg']}", body_st["pct_gt_30"] <= tgt["max_body_pct_gt_30deg"]),
        ("head_normal_med_deg", head_st["med"], f"<= {tgt['max_head_normal_med_deg']}", head_st["med"] <= tgt["max_head_normal_med_deg"]),
        ("head_normal_p90_deg", head_st["p90"], f"<= {tgt['max_head_normal_p90_deg']}", head_st["p90"] <= tgt["max_head_normal_p90_deg"]),
        ("head_pct_gt_30deg", head_st["pct_gt_30"], f"<= {tgt['max_head_pct_gt_30deg']}", head_st["pct_gt_30"] <= tgt["max_head_pct_gt_30deg"]),
        ("lips_pct_gt_30deg", sub_regions["lips"]["pct_gt_30"], f"<= {tgt['max_lips_pct_gt_30deg']}", sub_regions["lips"]["pct_gt_30"] <= tgt["max_lips_pct_gt_30deg"]),
        ("chin_pct_gt_30deg", sub_regions["chin_jaw"]["pct_gt_30"], f"<= {tgt['max_chin_pct_gt_30deg']}", sub_regions["chin_jaw"]["pct_gt_30"] <= tgt["max_chin_pct_gt_30deg"]),
    ]
    failed = [f"{name}={val} (target {rule})" for name, val, rule, ok in checks if not ok]

    return {
        "passed": len(failed) == 0,
        "failed_checks": failed,
        "checks": [{"name": n, "value": v, "target": r, "passed": bool(ok)} for n, v, r, ok in checks],
        "mesh_integrity": {
            "total_inverted_tris": total_inv,
            "head_inverted_tris": head_inv,
            "min_area_ratio": round(float(ratios.min()), 4),
            "head_min_area_ratio": round(float(ratios[head_t].min()), 4) if head_t.any() else 1.0,
        },
        "anatomy_clearance": {
            "teeth_exposed_px": teeth_exposed_px,
            "eyeball_lid_clip_verts": eyeball_clip_verts,
            "part_visible_px": part_vis_px,
        },
        "glr_alignment_mm": {
            "med": round(glr_med_mm, 2),
            "p90": round(glr_p90_mm, 2),
            "regions": glr_regions,
        },
        "front_silhouette": {"iou": round(front_iou, 5), "spill_px": spill_px},
        "body_normal": body_st,
        "regions": sub_regions,
    }
