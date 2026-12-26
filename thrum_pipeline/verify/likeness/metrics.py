"""Core likeness, ear, micro-detail sharpness, perceptual identity, and ray-lock metrics.

All thresholds include explicit calibrated wiggle room for non-identical multi-view
AI reference images (avoiding the 1 mm paralysis trap of `proof/80-surface`), while
hard-failing blurry textures, puffy/off-likeness geometry, bad ears, or prior-view drift.
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.color import rgb2lab
from skimage.metrics import structural_similarity as ssim

from ...contract import ROOT
from ..glb_audit import parse_glb_chunks

GNM_REPO_DIR = ROOT / ".cache" / "gnm"
GNM_HEAD_NPZ = GNM_REPO_DIR / "models" / "gnm_head_v4.npz"
GNM_PRED_MODELS_DIR = GNM_REPO_DIR / "prediction_models"

# Calibrated thresholds with honest multi-view wiggle room:
# tight enough to fail plastic dolls/blurry textures, loose enough never to stall on AI view noise.
DEFAULT_LIKENESS_THRESHOLDS: dict[str, float] = {
    "front_silhouette_iou_min": 0.88,
    "other_silhouette_iou_min": 0.82,
    "front_contour_p90_max_pct_h": 3.0,
    "oblique_contour_p90_max_pct_h": 4.5,
    "profile_contour_p90_max_pct_h": 4.8,
    "landmarks_front_median_mm_max": 2.4,
    "landmarks_front_p90_mm_max": 5.2,
    "landmarks_oblique_median_mm_max": 3.4,
    "ear_median_mm_max": 3.8,
    "profile_ear_relief_ratio_min": 0.45,
    "fine_sharpness_ratio_min": 0.55,
    "meso_sharpness_ratio_min": 0.60,
    "face_px_per_mm_min": 2.5,
    "perceptual_identity_min": 0.76,
    "ray_lock_prior_drift_median_mm_max": 1.0,
    "ray_lock_prior_drift_p95_mm_max": 2.5,
}

_GLR_CACHE: dict[str, tuple[Any, Any, dict[str, np.ndarray]]] = {}


def _find_glr_dir(preset: str = "vit_large") -> Path:
    sub = (
        "google/glr-v4/tfLite/glr_head_large_v4_0"
        if preset == "vit_large"
        else "google/glr-v4/tfLite/glr_head_small_v4_0"
    )
    for root in (GNM_PRED_MODELS_DIR, Path.home() / ".cache" / "kagglehub" / "models"):
        cand = root / sub
        if cand.is_dir():
            for mf in sorted(cand.rglob("model.tflite")):
                if (mf.parent / "metadata.json").is_file():
                    return mf.parent
    raise FileNotFoundError(f"Cached GLR checkpoint ({preset}) not found")


def _load_glr_and_regions(preset: str = "vit_large") -> tuple[Any, Any, dict[str, np.ndarray]]:
    """Load cached GLR model + IterativeDetector + exact GNM anatomical landmark region indices."""
    if preset in _GLR_CACHE:
        return _GLR_CACHE[preset]

    repo = str(GNM_REPO_DIR.resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.environ.setdefault("GNM_PREDICTION_CACHE_DIR", str(GNM_PRED_MODELS_DIR.resolve()))

    from gnm.prediction.predictors import landmarks as landmarks_mod
    from gnm.prediction.predictors.detectors import iterative_detector

    try:
        glr_dir = _find_glr_dir(preset)
    except FileNotFoundError:
        if preset != "edge_xxs":
            glr_dir = _find_glr_dir("edge_xxs")
        else:
            raise

    try:
        lm_model = landmarks_mod.LandmarkModel.from_custom_dir(str(glr_dir), accelerator="gpu")
    except Exception:
        lm_model = landmarks_mod.LandmarkModel.from_custom_dir(str(glr_dir))
    detector = iterative_detector.IterativeDetector(model=lm_model)

    meta = json.loads((glr_dir / "metadata.json").read_text(encoding="utf-8"))
    lidx = np.asarray(
        meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"], dtype=int
    )
    regions: dict[str, np.ndarray] = {}
    if GNM_HEAD_NPZ.is_file():
        h = np.load(GNM_HEAD_NPZ, allow_pickle=True)
        vg = {str(n): h["vertex_groups"][i] for i, n in enumerate(h["vertex_group_names"])}

        def _union(*names: str) -> np.ndarray:
            m = np.zeros(len(lidx), dtype=bool)
            for n in names:
                if n in vg:
                    m |= vg[n][lidx] > 0.5
            return np.flatnonzero(m)

        regions = {
            "left_eye": _union("left_eye"),
            "right_eye": _union("right_eye"),
            "eyes": _union("left_eye", "right_eye"),
            "eyelids": _union("left_orbital_region", "right_orbital_region"),
            "brows": _union("left_brow_region", "right_brow_region"),
            "nose": _union("nose_region"),
            "lips": _union("upper_lip", "lower_lip"),
            "chin": _union("chin_region"),
            "cheeks": _union("left_cheek_region", "right_cheek_region"),
            "zygomatic": _union("left_zygomatic_region", "right_zygomatic_region"),
            "ears": _union("ears"),
            "forehead": _union("forehead_region"),
        }
    _GLR_CACHE[preset] = (lm_model, detector, regions)
    return _GLR_CACHE[preset]


def detect_glr_landmarks(
    image_rgb: np.ndarray,
    *,
    preset: str = "vit_large",
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, np.ndarray]]:
    """Detect 729 dense 2D facial + ear landmarks `(729, 2)` and sigmas `(729,)`."""
    lm_model, detector, regions = _load_glr_and_regions(preset)
    rgb = np.ascontiguousarray(image_rgb[:, :, :3], dtype=np.uint8)
    boxes = detector.predict_from_image(rgb)
    if len(boxes) == 0:
        return None, None, regions
    roi = lm_model.roi_from_box(boxes[0])
    pred = lm_model.predict_from_image(rgb, roi=roi)
    coords = np.asarray(pred.image_coordinates[0], dtype=np.float64)
    sigmas = np.asarray(pred.image_sigmas[0], dtype=np.float64)
    if sigmas.ndim == 2:
        sigmas = np.mean(sigmas, axis=-1)
    return coords, sigmas, regions


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    eroded = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=1)
    return (m > 0) & (eroded == 0)


def measure_silhouette_contour(
    ref_mask: np.ndarray,
    render_mask: np.ndarray,
    *,
    reference_height_mm: float | None = None,
) -> dict[str, Any]:
    """Measure whole-body or head silhouette IoU and bidirectional boundary contour error."""
    rm = np.asarray(ref_mask, dtype=bool)
    cm = np.asarray(render_mask, dtype=bool)
    if rm.shape != cm.shape:
        cm = (
            cv2.resize(cm.astype(np.uint8) * 255, (rm.shape[1], rm.shape[0]), interpolation=cv2.INTER_NEAREST)
            > 127
        )

    inter = int(np.logical_and(rm, cm).sum())
    union = int(np.logical_or(rm, cm).sum())
    iou = float(inter / max(1, union))

    rb = _mask_boundary(rm)
    cb = _mask_boundary(cm)
    if not np.any(rb) or not np.any(cb):
        return {
            "iou": iou,
            "contour_median_px": 999.0,
            "contour_mean_px": 999.0,
            "contour_p90_px": 999.0,
            "contour_p95_px": 999.0,
            "contour_p90_pct_h": 100.0,
            "ref_height_px": 0.0,
        }

    dt_ref = distance_transform_edt(~rb)
    dt_ren = distance_transform_edt(~cb)
    d_r2c = dt_ren[rb]
    d_c2r = dt_ref[cb]
    d_all = np.concatenate([d_r2c, d_c2r])

    ys = np.nonzero(rm)[0]
    ref_h_px = float(max(1, int(ys.max()) - int(ys.min()) + 1))

    out: dict[str, Any] = {
        "iou": round(iou, 4),
        "ref_height_px": round(ref_h_px, 2),
        "contour_median_px": round(float(np.median(d_all)), 3),
        "contour_mean_px": round(float(np.mean(d_all)), 3),
        "contour_p90_px": round(float(np.percentile(d_all, 90)), 3),
        "contour_p95_px": round(float(np.percentile(d_all, 95)), 3),
        "contour_median_pct_h": round(float(np.median(d_all) / ref_h_px * 100.0), 3),
        "contour_p90_pct_h": round(float(np.percentile(d_all, 90) / ref_h_px * 100.0), 3),
        "contour_p95_pct_h": round(float(np.percentile(d_all, 95) / ref_h_px * 100.0), 3),
    }
    if reference_height_mm is not None and reference_height_mm > 0:
        mm_per_px = float(reference_height_mm) / ref_h_px
        out["contour_median_mm"] = round(float(np.median(d_all) * mm_per_px), 3)
        out["contour_mean_mm"] = round(float(np.mean(d_all) * mm_per_px), 3)
        out["contour_p90_mm"] = round(float(np.percentile(d_all, 90) * mm_per_px), 3)
        out["contour_p95_mm"] = round(float(np.percentile(d_all, 95) * mm_per_px), 3)
    return out


def _fit_similarity_2d(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit 2D similarity transform `s * (src @ R.T) + t` minimizing ||dst - pred||."""
    s_mean = src.mean(axis=0)
    d_mean = dst.mean(axis=0)
    sc = src - s_mean
    dc = dst - d_mean
    var_s = float(np.sum(sc * sc))
    if var_s < 1e-12:
        return 1.0, np.eye(2), d_mean - s_mean
    cov = sc.T @ dc
    u, sig, vt = np.linalg.svd(cov)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1.0
        sig[-1] *= -1.0
        r = vt.T @ u.T
    scale = float(np.sum(sig) / var_s)
    t = d_mean - scale * (s_mean @ r.T)
    return scale, r, t


def measure_facial_landmarks_glr(
    ref_rgb: np.ndarray,
    render_rgb: np.ndarray,
    *,
    ipd_mm: float = 62.5,
    preset: str = "vit_large",
    ref_coords: np.ndarray | None = None,
    render_coords: np.ndarray | None = None,
    regions: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compare dense 729 GLR landmarks between reference and render in IPD-normalized mm.

    Reports BOTH raw camera-registered error and similarity-aligned pure shape error
    (separating framing drift from true anatomical likeness), per-region mm scorecards,
    and signed anatomical proportion biases (jaw width, brow height, eye height, nose width, etc.).
    """
    if ref_coords is None or regions is None:
        ref_coords, ref_sig, regions = detect_glr_landmarks(ref_rgb, preset=preset)
    else:
        ref_sig = None
    if render_coords is None:
        render_coords, ren_sig, _ = detect_glr_landmarks(render_rgb, preset=preset)
    else:
        ren_sig = None

    if ref_coords is None or render_coords is None or not regions:
        return {"detected": False, "reason": "Face not detected in reference or render"}

    le_idx = regions["left_eye"]
    re_idx = regions["right_eye"]
    ref_le = ref_coords[le_idx].mean(axis=0)
    ref_re = ref_coords[re_idx].mean(axis=0)
    ipd_px = float(np.linalg.norm(ref_le - ref_re))
    if ipd_px < 8.0:
        return {"detected": False, "reason": f"Degenerate IPD ({ipd_px:.2f} px)"}
    mm_per_px = float(ipd_mm) / ipd_px

    # Align render landmarks onto reference using stable ocular+nose anchors (pure shape likeness)
    anchor_idx = np.unique(np.concatenate([regions["eyes"], regions["nose"]]))
    scale, r2, t2 = _fit_similarity_2d(render_coords[anchor_idx], ref_coords[anchor_idx])
    ren_aligned = scale * (render_coords @ r2.T) + t2[None, :]

    # Compute per-region error in IPD-normalized mm
    raw_err_mm = np.linalg.norm(render_coords - ref_coords, axis=1) * mm_per_px
    shape_err_mm = np.linalg.norm(ren_aligned - ref_coords, axis=1) * mm_per_px

    per_region: dict[str, dict[str, float]] = {}
    for rname, idx in regions.items():
        if len(idx) == 0:
            continue
        se = shape_err_mm[idx]
        re = raw_err_mm[idx]
        per_region[rname] = {
            "count": int(len(idx)),
            "shape_median_mm": round(float(np.median(se)), 3),
            "shape_p90_mm": round(float(np.percentile(se, 90)), 3),
            "raw_median_mm": round(float(np.median(re)), 3),
        }

    # Signed anatomical proportion biases (positive = render larger/wider/higher than reference)
    def _span_x(pts: np.ndarray, idx: np.ndarray) -> float:
        return float(pts[idx, 0].max() - pts[idx, 0].min()) * mm_per_px

    def _span_y(pts: np.ndarray, idx: np.ndarray) -> float:
        return float(pts[idx, 1].max() - pts[idx, 1].min()) * mm_per_px

    eye_mid_y_ref = 0.5 * (ref_le[1] + ref_re[1])
    eye_mid_y_ren = 0.5 * (ren_aligned[le_idx, 1].mean() + ren_aligned[re_idx, 1].mean())
    # In image coords, smaller Y is higher on the face; positive brow_height_delta = higher brow
    brow_h_ref = (eye_mid_y_ref - float(ref_coords[regions["brows"], 1].mean())) * mm_per_px
    brow_h_ren = (eye_mid_y_ren - float(ren_aligned[regions["brows"], 1].mean())) * mm_per_px

    biases = {
        "cheek_width_delta_mm": round(_span_x(ren_aligned, regions["cheeks"]) - _span_x(ref_coords, regions["cheeks"]), 2),
        "zygomatic_width_delta_mm": round(_span_x(ren_aligned, regions["zygomatic"]) - _span_x(ref_coords, regions["zygomatic"]), 2),
        "chin_width_delta_mm": round(_span_x(ren_aligned, regions["chin"]) - _span_x(ref_coords, regions["chin"]), 2),
        "nose_width_delta_mm": round(_span_x(ren_aligned, regions["nose"]) - _span_x(ref_coords, regions["nose"]), 2),
        "lip_width_delta_mm": round(_span_x(ren_aligned, regions["lips"]) - _span_x(ref_coords, regions["lips"]), 2),
        "lip_height_delta_mm": round(_span_y(ren_aligned, regions["lips"]) - _span_y(ref_coords, regions["lips"]), 2),
        "eyelid_height_delta_mm": round(_span_y(ren_aligned, regions["eyelids"]) - _span_y(ref_coords, regions["eyelids"]), 2),
        "brow_height_delta_mm": round(float(brow_h_ren - brow_h_ref), 2),
        "ear_span_delta_mm": round(_span_x(ren_aligned, regions["ears"]) - _span_x(ref_coords, regions["ears"]), 2),
    }

    face_core = np.unique(
        np.concatenate(
            [regions["eyes"], regions["eyelids"], regions["brows"], regions["nose"], regions["lips"], regions["chin"], regions["cheeks"]]
        )
    )
    return {
        "detected": True,
        "preset": preset,
        "ipd_px": round(ipd_px, 2),
        "mm_per_px": round(mm_per_px, 5),
        "alignment_scale_ratio": round(scale, 4),
        "overall_shape_median_mm": round(float(np.median(shape_err_mm[face_core])), 3),
        "overall_shape_p90_mm": round(float(np.percentile(shape_err_mm[face_core], 90)), 3),
        "overall_raw_median_mm": round(float(np.median(raw_err_mm[face_core])), 3),
        "regions": per_region,
        "proportion_biases_mm": biases,
        "_ref_coords": ref_coords,
        "_render_coords": render_coords,
        "_render_aligned": ren_aligned,
        "_regions": regions,
    }


def measure_ear_likeness(
    ref_rgb: np.ndarray,
    render_rgb: np.ndarray,
    ref_mask: np.ndarray,
    render_mask: np.ndarray,
    *,
    view_kind: str = "front",
    glr_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dedicated ear placement, protrusion, and contour check (front, oblique, and profile)."""
    out: dict[str, Any] = {"view_kind": view_kind}

    if glr_result and glr_result.get("detected"):
        regions = glr_result["_regions"]
        ear_idx = regions.get("ears", np.array([], dtype=int))
        if len(ear_idx) > 0:
            ear_reg = glr_result["regions"]["ears"]
            out["glr_ear_shape_median_mm"] = ear_reg["shape_median_mm"]
            out["glr_ear_shape_p90_mm"] = ear_reg["shape_p90_mm"]
            out["ear_span_delta_mm"] = glr_result["proportion_biases_mm"]["ear_span_delta_mm"]

            # Measure fine relief contrast inside the ear crop (detects smooth ear blobs vs helix/concha detail).
            rc = glr_result["_ref_coords"][ear_idx]
            cc = glr_result["_render_coords"][ear_idx]
            h, w = ref_rgb.shape[:2]

            def _crop_grad(img: np.ndarray, pts: np.ndarray) -> float:
                x0 = max(0, int(pts[:, 0].min()) - 8)
                x1 = min(w, int(pts[:, 0].max()) + 8)
                y0 = max(0, int(pts[:, 1].min()) - 8)
                y1 = min(h, int(pts[:, 1].max()) + 8)
                if x1 - x0 < 12 or y1 - y0 < 12:
                    return 0.0
                gray = cv2.cvtColor(img[y0:y1, x0:x1, :3], cv2.COLOR_RGB2GRAY).astype(np.float64)
                gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
                return float(np.mean(np.hypot(gx, gy)))

            # Split left vs right ear by x relative to face midline
            mid_x = float(glr_result["_ref_coords"][regions["nose"], 0].mean())
            l_m = rc[:, 0] < mid_x
            r_m = ~l_m
            ratios = []
            for side_m in (l_m, r_m):
                if side_m.sum() >= 5:
                    g_ref = _crop_grad(ref_rgb, rc[side_m])
                    g_ren = _crop_grad(render_rgb, cc[side_m])
                    if g_ref > 1e-3:
                        ratios.append(g_ren / g_ref)
            if ratios:
                out["ear_detail_contrast_ratio"] = round(float(np.mean(ratios)), 3)

    # In profile views (`east`/`west`), measure the central ear zone (mid-head band where ear sits)
    if view_kind in ("profile", "east", "west"):
        ys, xs = np.nonzero(ref_mask)
        if len(ys) > 50:
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            h_box = y1 - y0
            w_box = x1 - x0
            # Anatomical ear window in profile: vertical 38%..66% from crown, horizontal middle 35%..68%
            ey0 = y0 + int(0.38 * h_box)
            ey1 = y0 + int(0.66 * h_box)
            ex0 = x0 + int(0.32 * w_box)
            ex1 = x0 + int(0.68 * w_box)
            ref_crop = ref_rgb[ey0:ey1, ex0:ex1, :3]
            ren_crop = render_rgb[ey0:ey1, ex0:ex1, :3]
            if ref_crop.size > 0 and ren_crop.shape == ref_crop.shape:
                g_ref = cv2.cvtColor(ref_crop, cv2.COLOR_RGB2GRAY).astype(np.float64)
                g_ren = cv2.cvtColor(ren_crop, cv2.COLOR_RGB2GRAY).astype(np.float64)
                out["profile_ear_ssim"] = round(float(ssim(g_ref, g_ren, data_range=255.0)), 4)
                gr_ref = float(np.mean(np.hypot(cv2.Sobel(g_ref, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(g_ref, cv2.CV_64F, 0, 1, ksize=3))))
                gr_ren = float(np.mean(np.hypot(cv2.Sobel(g_ren, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(g_ren, cv2.CV_64F, 0, 1, ksize=3))))
                out["profile_ear_relief_ratio"] = round(gr_ren / max(1e-4, gr_ref), 3)

    return out


def measure_surface_fidelity(
    ref_rgb: np.ndarray,
    render_rgb: np.ndarray,
    *,
    glr_result: dict[str, Any] | None = None,
    ipd_mm: float = 62.5,
) -> dict[str, Any]:
    """Measure multi-scale fine (0.25-1.0 mm) & meso (1.0-4.0 mm) skin sharpness and CIE76 ΔE.

    Uses registered interior face patches (left cheek, right cheek, nose bridge, forehead, lips)
    so blurry watercolor baking fails immediately while allowing honest lighting wiggle room.
    """
    if not glr_result or not glr_result.get("detected"):
        return {"available": False, "reason": "No face landmarks for patch registration"}

    regions = glr_result["_regions"]
    ref_pts = glr_result["_ref_coords"]
    ren_pts = glr_result["_render_coords"]
    mm_per_px = float(glr_result["mm_per_px"])
    px_per_mm = 1.0 / max(1e-6, mm_per_px)

    # Spatial filter sigmas in pixels corresponding to physical mm bands:
    # fine: 0.25..1.0 mm (pores, freckles, stubble, lip lines)
    # meso: 1.0..4.0 mm (wrinkles, cheek folds, scars)
    sig_fine_lo = max(0.5, 0.25 * px_per_mm)
    sig_fine_hi = max(1.2, 1.0 * px_per_mm)
    sig_meso_hi = max(3.0, 4.0 * px_per_mm)

    h, w = ref_rgb.shape[:2]
    patch_specs = [
        ("nose", regions["nose"]),
        ("cheeks", regions["cheeks"]),
        ("lips", regions["lips"]),
        ("forehead", regions["forehead"]),
    ]

    fine_ratios: list[float] = []
    meso_ratios: list[float] = []
    delta_es: list[float] = []
    patches_out: dict[str, Any] = {}

    for pname, idx in patch_specs:
        if len(idx) < 5:
            continue
        p_ref = ref_pts[idx]
        p_ren = ren_pts[idx]

        def _extract_patch(img: np.ndarray, pts: np.ndarray) -> np.ndarray | None:
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            rx = max(16, int(0.55 * (pts[:, 0].max() - pts[:, 0].min())))
            ry = max(16, int(0.55 * (pts[:, 1].max() - pts[:, 1].min())))
            x0, x1 = max(0, int(cx) - rx), min(w, int(cx) + rx)
            y0, y1 = max(0, int(cy) - ry), min(h, int(cy) + ry)
            if x1 - x0 < 16 or y1 - y0 < 16:
                return None
            return img[y0:y1, x0:x1, :3]

        pr = _extract_patch(ref_rgb, p_ref)
        pc = _extract_patch(render_rgb, p_ren)
        if pr is None or pc is None:
            continue
        # Match patch size cleanly so frequency bands are apples-to-apples
        ph, pw = min(pr.shape[0], pc.shape[0]), min(pr.shape[1], pc.shape[1])
        pr = cv2.resize(pr, (pw, ph), interpolation=cv2.INTER_AREA)
        pc = cv2.resize(pc, (pw, ph), interpolation=cv2.INTER_AREA)

        lab_r = rgb2lab(pr.astype(np.float64) / 255.0)
        lab_c = rgb2lab(pc.astype(np.float64) / 255.0)
        lr, lc = lab_r[:, :, 0], lab_c[:, :, 0]

        fine_r = gaussian_filter(lr, sig_fine_lo) - gaussian_filter(lr, sig_fine_hi)
        fine_c = gaussian_filter(lc, sig_fine_lo) - gaussian_filter(lc, sig_fine_hi)
        meso_r = gaussian_filter(lr, sig_fine_hi) - gaussian_filter(lr, sig_meso_hi)
        meso_c = gaussian_filter(lc, sig_fine_hi) - gaussian_filter(lc, sig_meso_hi)

        fr = float(np.std(fine_c) / max(1e-4, float(np.std(fine_r))))
        mr = float(np.std(meso_c) / max(1e-4, float(np.std(meso_r))))
        # Median colour difference on mean patch colour (ignores small local misalignment)
        de = float(np.linalg.norm(lab_r.mean(axis=(0, 1)) - lab_c.mean(axis=(0, 1))))

        fine_ratios.append(fr)
        meso_ratios.append(mr)
        delta_es.append(de)
        patches_out[pname] = {
            "fine_sharpness_ratio": round(fr, 3),
            "meso_sharpness_ratio": round(mr, 3),
            "color_delta_e": round(de, 2),
        }

    return {
        "available": len(fine_ratios) > 0,
        "observed_px_per_mm": round(px_per_mm, 3),
        "fine_sharpness_ratio_median": round(float(np.median(fine_ratios)), 3) if fine_ratios else 0.0,
        "meso_sharpness_ratio_median": round(float(np.median(meso_ratios)), 3) if meso_ratios else 0.0,
        "color_delta_e_median": round(float(np.median(delta_es)), 2) if delta_es else 99.0,
        "patches": patches_out,
    }


def measure_glb_texel_density(glb_path: Path) -> dict[str, Any]:
    """Measure effective UV texel density (px/mm) on the primary head/body skin mesh inside a GLB."""
    gltf, bin_chunk = parse_glb_chunks(Path(glb_path))
    images = gltf.get("images", [])
    bvs = gltf.get("bufferViews", [])
    textures = gltf.get("textures", [])
    materials = gltf.get("materials", [])

    # Decode image sizes
    img_sizes: list[tuple[int, int]] = []
    for im in images:
        bv_idx = im.get("bufferView")
        if bv_idx is None:
            img_sizes.append((0, 0))
            continue
        bv = bvs[bv_idx]
        raw = bin_chunk[int(bv.get("byteOffset", 0)) : int(bv.get("byteOffset", 0)) + int(bv["byteLength"])]
        with Image.open(io.BytesIO(raw)) as pil:
            img_sizes.append(pil.size)

    def _read_f32(acc_idx: int, comp: int) -> np.ndarray:
        acc = gltf["accessors"][acc_idx]
        bv = bvs[acc["bufferView"]]
        off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        cnt = int(acc["count"])
        stride = int(bv.get("byteStride") or (4 * comp))
        if stride == 4 * comp:
            return np.frombuffer(bin_chunk, dtype="<f4", count=cnt * comp, offset=off).reshape(cnt, comp).astype(np.float64)
        out = np.empty((cnt, comp), dtype=np.float64)
        for i in range(cnt):
            out[i] = np.frombuffer(bin_chunk, dtype="<f4", count=comp, offset=off + i * stride)
        return out

    def _read_indices(acc_idx: int) -> np.ndarray:
        acc = gltf["accessors"][acc_idx]
        bv = bvs[acc["bufferView"]]
        off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        cnt = int(acc["count"])
        dt = {5121: "<u1", 5123: "<u2", 5125: "<u4"}[acc["componentType"]]
        return np.frombuffer(bin_chunk, dtype=dt, count=cnt, offset=off).astype(np.int64)

    skin_prim_reports = []
    _non_skin_tokens = (
        "eye", "cornea", "teeth", "gum", "gingiva", "tongue", "mouth", "lid",
        "hair", "groom", "brow", "lash", "cap", "strand", "card",
        "knit", "trouser", "collar", "zipper", "piping", "canvas", "boot", "hands",
        "jacket", "cloth", "shoe", "shirt", "coat",
    )
    for mesh in gltf.get("meshes", []):
        mname = str(mesh.get("name", ""))
        if any(tok in mname.lower() for tok in _non_skin_tokens):
            continue
        for pi, prim in enumerate(mesh.get("primitives", [])):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs or "TEXCOORD_0" not in attrs:
                continue
            mat_idx = prim.get("material")
            tex_w, tex_h = 0, 0
            if mat_idx is not None and mat_idx < len(materials):
                pbr = materials[mat_idx].get("pbrMetallicRoughness", {})
                bct = pbr.get("baseColorTexture", {})
                if "index" in bct and bct["index"] < len(textures):
                    src_idx = textures[bct["index"]].get("source")
                    if src_idx is not None and src_idx < len(img_sizes):
                        tex_w, tex_h = img_sizes[src_idx]
            if tex_w == 0 or tex_h == 0:
                continue

            pos = _read_f32(attrs["POSITION"], 3)
            uv = _read_f32(attrs["TEXCOORD_0"], 2)
            # Detect unit scale (metres vs mm)
            span_y = float(np.ptp(pos[:, 1]))
            scale_to_mm = 1000.0 if span_y < 10.0 else 1.0
            pos_mm = pos * scale_to_mm

            if "indices" in prim:
                tris = _read_indices(prim["indices"]).reshape(-1, 3)
            else:
                tris = np.arange(len(pos)).reshape(-1, 3)

            # Focus on the top 22% of the mesh height (head/face region) for face texel density!
            y_max = float(pos_mm[:, 1].max())
            y_min = float(pos_mm[:, 1].min())
            head_cut = y_max - max(220.0, 0.22 * (y_max - y_min))
            tri_y = pos_mm[tris, 1].mean(axis=1)
            head_tris = tris[tri_y >= head_cut]
            if len(head_tris) < 10:
                head_tris = tris

            p0, p1, p2 = pos_mm[head_tris[:, 0]], pos_mm[head_tris[:, 1]], pos_mm[head_tris[:, 2]]
            area_3d = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)

            u0 = uv[head_tris[:, 0]] * np.array([tex_w, tex_h])
            u1 = uv[head_tris[:, 1]] * np.array([tex_w, tex_h])
            u2 = uv[head_tris[:, 2]] * np.array([tex_w, tex_h])
            area_px = 0.5 * np.abs((u1[:, 0] - u0[:, 0]) * (u2[:, 1] - u0[:, 1]) - (u2[:, 0] - u0[:, 0]) * (u1[:, 1] - u0[:, 1]))

            valid = area_3d > 1e-4
            if not np.any(valid):
                continue
            px_per_mm = np.sqrt(area_px[valid] / area_3d[valid])
            skin_prim_reports.append(
                {
                    "mesh": mname,
                    "primitive": pi,
                    "texture_size": [tex_w, tex_h],
                    "head_triangles": int(len(head_tris)),
                    "face_px_per_mm_median": round(float(np.median(px_per_mm)), 3),
                    "face_px_per_mm_p10": round(float(np.percentile(px_per_mm, 10)), 3),
                }
            )

    best_density = max((r["face_px_per_mm_median"] for r in skin_prim_reports), default=0.0)
    return {
        "face_px_per_mm_median": round(best_density, 3),
        "primitives": skin_prim_reports,
    }


def _face_crop_aligned(img: np.ndarray, pts: np.ndarray, out_size: int = 224) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(x1 - x0, y1 - y0) * 1.25
    bx0 = max(0, int(round(cx - 0.5 * side)))
    by0 = max(0, int(round(cy - 0.5 * side)))
    bx1 = min(w, int(round(cx + 0.5 * side)))
    by1 = min(h, int(round(cy + 0.5 * side)))
    crop = img[by0:by1, bx0:bx1, :3]
    if crop.size == 0:
        crop = img[:, :, :3]
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)


def _hog_gabor_descriptor(crop_rgb: np.ndarray) -> np.ndarray:
    """Fast, 100% offline illumination-robust multi-scale structural face descriptor."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # Local contrast normalization (removes lighting/exposure bias)
    blur = cv2.GaussianBlur(gray, (0, 0), 7.0)
    norm = (gray - blur) / (np.sqrt(cv2.GaussianBlur((gray - blur) ** 2, (0, 0), 7.0)) + 0.05)

    feats = []
    # Multi-scale oriented gradient histograms across a 4x4 spatial grid (captures exact facial layout)
    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) * (8.0 / (2.0 * np.pi))
    bins = np.clip(np.floor(ang).astype(int), 0, 7)

    gh, gw = gray.shape
    for r in range(4):
        for c in range(4):
            y0, y1 = r * gh // 4, (r + 1) * gh // 4
            x0, x1 = c * gw // 4, (c + 1) * gw // 4
            hist = np.bincount(bins[y0:y1, x0:x1].ravel(), weights=mag[y0:y1, x0:x1].ravel(), minlength=8)
            feats.append(hist)
    vec = np.concatenate(feats).astype(np.float64)
    return vec / max(1e-8, float(np.linalg.norm(vec)))


def measure_perceptual_identity(
    ref_rgb: np.ndarray,
    render_rgb: np.ndarray,
    *,
    glr_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute illumination-normalized perceptual identity similarity on aligned face crops."""
    if glr_result and glr_result.get("detected"):
        regions = glr_result["_regions"]
        core = np.unique(
            np.concatenate([regions["eyes"], regions["brows"], regions["nose"], regions["lips"], regions["chin"], regions["cheeks"]])
        )
        c_ref = _face_crop_aligned(ref_rgb, glr_result["_ref_coords"][core], out_size=224)
        c_ren = _face_crop_aligned(render_rgb, glr_result["_render_coords"][core], out_size=224)
    else:
        c_ref = cv2.resize(ref_rgb[:, :, :3], (224, 224), interpolation=cv2.INTER_AREA)
        c_ren = cv2.resize(render_rgb[:, :, :3], (224, 224), interpolation=cv2.INTER_AREA)

    # 1. Structural SSIM on illumination-normalized luminance
    gr = cv2.cvtColor(c_ref, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gc = cv2.cvtColor(c_ren, cv2.COLOR_RGB2GRAY).astype(np.float64)
    # Zero-mean unit-variance normalize both crops so exposure differences don't distort SSIM
    gr_n = np.clip((gr - gr.mean()) / max(1e-4, gr.std()) * 42.0 + 128.0, 0, 255)
    gc_n = np.clip((gc - gc.mean()) / max(1e-4, gc.std()) * 42.0 + 128.0, 0, 255)
    ssim_val = float(ssim(gr_n, gc_n, data_range=255.0))

    # 2. Multi-scale spatial gradient cosine similarity (sensitive to exact bone/brow/nose/lip geometry)
    f_ref = _hog_gabor_descriptor(c_ref)
    f_ren = _hog_gabor_descriptor(c_ren)
    grad_cos = float(np.dot(f_ref, f_ren))

    # Combined perceptual likeness score in [0, 1]
    combined = 0.55 * grad_cos + 0.45 * max(0.0, ssim_val)
    return {
        "perceptual_score": round(combined, 4),
        "structural_cosine": round(grad_cos, 4),
        "normalized_ssim": round(ssim_val, 4),
    }


def evaluate_ray_lock_step(
    before_view_reports: dict[str, dict[str, Any]],
    after_view_reports: dict[str, dict[str, Any]],
    *,
    locked_views: list[str],
    new_view: str,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Progressive ray-lock gate: verify `new_view` improved without breaking `locked_views`.

    Allows explicit calibrated wiggle room (`ray_lock_prior_drift_median_mm_max`,
    `ray_lock_prior_drift_p95_mm_max`) so imperfect AI turnarounds don't stall fitting.
    """
    th = thresholds or DEFAULT_LIKENESS_THRESHOLDS
    reasons: list[str] = []
    locked_drifts: dict[str, dict[str, float]] = {}

    for vname in locked_views:
        b = before_view_reports.get(vname)
        a = after_view_reports.get(vname)
        if not b or not a:
            reasons.append(f"Missing locked view '{vname}' in before/after reports")
            continue
        b_med = float(b["silhouette"].get("contour_median_mm", b["silhouette"].get("contour_median_pct_h", 0.0)))
        a_med = float(a["silhouette"].get("contour_median_mm", a["silhouette"].get("contour_median_pct_h", 0.0)))
        b_p95 = float(b["silhouette"].get("contour_p95_mm", b["silhouette"].get("contour_p95_pct_h", 0.0)))
        a_p95 = float(a["silhouette"].get("contour_p95_mm", a["silhouette"].get("contour_p95_pct_h", 0.0)))
        drift_med = a_med - b_med
        drift_p95 = a_p95 - b_p95
        locked_drifts[vname] = {
            "median_drift": round(drift_med, 3),
            "p95_drift": round(drift_p95, 3),
        }
        if drift_med > th["ray_lock_prior_drift_median_mm_max"]:
            reasons.append(
                f"Locked view '{vname}' regressed by +{drift_med:.2f} mm median "
                f"(limit {th['ray_lock_prior_drift_median_mm_max']} mm)"
            )
        if drift_p95 > th["ray_lock_prior_drift_p95_mm_max"]:
            reasons.append(
                f"Locked view '{vname}' regressed by +{drift_p95:.2f} mm p95 "
                f"(limit {th['ray_lock_prior_drift_p95_mm_max']} mm)"
            )

    new_gain = None
    if new_view in before_view_reports and new_view in after_view_reports:
        bs = before_view_reports[new_view]["silhouette"]
        as_ = after_view_reports[new_view]["silhouette"]
        b_new = float(bs["contour_p90_mm"] if "contour_p90_mm" in bs else bs.get("contour_p90_pct_h", 0.0))
        a_new = float(as_["contour_p90_mm"] if "contour_p90_mm" in as_ else as_.get("contour_p90_pct_h", 0.0))
        new_gain = round(b_new - a_new, 3)
        if new_gain < -0.25:
            reasons.append(f"New view '{new_view}' got worse (gain={new_gain:.3f})")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "new_view": new_view,
        "new_view_p90_gain": new_gain,
        "locked_drifts": locked_drifts,
    }
