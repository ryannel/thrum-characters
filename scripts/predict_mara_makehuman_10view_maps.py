"""Predict un-webbed 4K->2218x3328 masks, multiscale Lotus-Normal maps (with tight Face & Hand tiles),
and native 2218-res smooth-crease Poisson depth maps for Mara's 10-view MakeHuman turnaround.

Runs 100% locally on Apple Silicon MPS using cached `workspace/_models/lotus-normal-d-v1-1`.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/scratch")

from predict_mara_fullbody_maps import LotusNormalEstimator
from thrum_pipeline.sculpt.normal_depth import decode_normal_map, integrate_normal_guided_depth
from thrum_pipeline.verify.likeness.camera_solve import extract_foreground_mask
from thrum_pipeline.verify.sculpt_fidelity.body_diagnostics import (
    audit_mask_webbing,
    audit_reference_depth,
    audit_reference_normals,
)

OUT = ROOT / "workspace" / "mara-makehuman-10view"
VIEWS_DIR = OUT / "views"
MAPS_DIR = OUT / "maps"
ART = Path("/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/showcase/mara_makehuman_10view")
VIEWS = ["front", "front_west", "front_east", "above", "below", "west", "east", "back_west", "back_east", "back"]
MAP_W, MAP_H = 2218, 3328


def predict_multiscale_10view(est: LotusNormalEstimator, rgb_np: np.ndarray, mask_np: np.ndarray, view_name: str) -> np.ndarray:
    """High-res tiled Lotus-Normal with dedicated tight Face, Bust, AND Left/Right Hand tiles."""
    h, w = rgb_np.shape[:2]
    rgb_clean = est._neutralize_pelvic_blue_to_skin(rgb_np, mask_np)
    n_global = est.predict_tile(rgb_clean, max_side=960)

    ys, xs = np.nonzero(mask_np)
    if len(xs) < 200:
        return n_global
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh = max(1, y1 - y0)
    cx = 0.5 * (x0 + x1)

    # Head center X (for tilted / oblique views where head isn't at full-mask bbox center!)
    head_sel = ys < (y0 + int(0.16 * bh))
    hcx = float(np.median(xs[head_sel])) if np.any(head_sel) else cx

    tile_specs = [
        # (yf0, yf1, center_x, half_w_frac, weight, boost_micro, hp_gain)
        (-0.015, 0.165, hcx, 0.115, 0.96, False, 0.0),   # Dedicated tight 4K Head/Face/Ears tile!
        (-0.020, 0.220, hcx, 0.175, 0.72, False, 0.0),   # Head + Neck transition
        (0.11,   0.29,  cx,  0.28,  0.85, True,  1.05),  # Neck + clavicles + deltoids + armpits
        (0.20,   0.40,  cx,  0.26,  0.88, True,  1.20),  # Chest + bust + ribs + lateral flanks
        (0.24,   0.36,  cx,  0.17,  0.88, True,  1.45),  # Tight bust/nipple tile
        (0.34,   0.52,  cx,  0.25,  0.85, True,  0.90),  # Abdomen + navel overlapping pelvis
        (0.40,   0.66,  cx,  0.28,  0.85, False, 0.0),   # Pelvis + hips + glutes
        (0.60,   0.83,  cx,  0.22,  0.90, True,  1.25),  # Knees + patella + quads
        (0.78,   1.02,  cx,  0.22,  0.80, True,  0.95),  # Calves + ankles + feet
    ]
    # Add BOTH forearm tiles AND ultra-tight dedicated Left/Right Hand tiles on non-profile views!
    if view_name not in ("west", "east"):
        tile_specs.extend([
            (0.15, 0.44, cx - 0.27 * bh, 0.18, 0.85, True, 0.85),  # Viewer-left forearm + hand
            (0.15, 0.44, cx + 0.27 * bh, 0.18, 0.85, True, 0.85),  # Viewer-right forearm + hand
            (0.14, 0.34, float(x0) + 0.08 * bh, 0.115, 0.95, False, 0.0),  # Tight viewer-left Hand + Fingers!
            (0.14, 0.34, float(x1) - 0.08 * bh, 0.115, 0.95, False, 0.0),  # Tight viewer-right Hand + Fingers!
        ])
    else:
        # Profile forward-reaching hands tile
        hand_x = float(x0) + 0.08 * bh if view_name == "west" else float(x1) - 0.08 * bh
        tile_specs.append((0.18, 0.42, hand_x, 0.14, 0.90, False, 0.0))

    accum = n_global * 0.22
    w_sum = np.full((h, w, 1), 0.22, dtype=np.float32)

    for yf0, yf1, tcx, hwf, bw, boost_micro, hp_gain in tile_specs:
        ty0 = max(0, int(round(y0 + yf0 * bh)))
        ty1 = min(h, int(round(y0 + yf1 * bh)))
        tx0 = max(0, int(round(tcx - hwf * bh)))
        tx1 = min(w, int(round(tcx + hwf * bh)))
        if (ty1 - ty0) < 128 or (tx1 - tx0) < 128:
            continue
        sub_m = mask_np[ty0:ty1, tx0:tx1]
        if int(sub_m.sum()) < 400:
            continue
        crop = rgb_clean[ty0:ty1, tx0:tx1]
        n_tile = est.predict_tile(crop, max_side=768)

        if boost_micro and hp_gain > 0.0:
            crop_gray = est._neutralize_blue_pigment(crop)
            n_gray = est.predict_tile(crop_gray, max_side=768)
            hp_gray = n_gray - cv2.GaussianBlur(n_gray, (0, 0), sigmaX=16.0)
            hp_orig = n_tile - cv2.GaussianBlur(n_tile, (0, 0), sigmaX=16.0)
            n_tile = n_tile + float(hp_gain) * (hp_gray - 0.25 * hp_orig)
            n_tile /= np.maximum(1e-6, np.linalg.norm(n_tile, axis=-1, keepdims=True))

        th, tw = ty1 - ty0, tx1 - tx0
        wy = np.sin(np.pi * np.linspace(0.02, 0.98, th, dtype=np.float32)) ** 1.5
        wx = np.sin(np.pi * np.linspace(0.02, 0.98, tw, dtype=np.float32)) ** 1.5
        win = (wy[:, None] * wx[None, :])[..., None] * float(bw)

        H_cov = n_tile[sub_m].T @ n_global[ty0:ty1, tx0:tx1][sub_m]
        u_s, _, vt_s = np.linalg.svd(H_cov)
        R = vt_s.T @ u_s.T
        if np.linalg.det(R) < 0:
            vt_s[-1, :] *= -1.0
            R = vt_s.T @ u_s.T
        n_tile = (n_tile @ R.T).astype(np.float32)

        accum[ty0:ty1, tx0:tx1] += n_tile * win
        w_sum[ty0:ty1, tx0:tx1] += win
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    fused = accum / np.maximum(1e-6, w_sum)
    fused /= np.maximum(1e-6, np.linalg.norm(fused, axis=-1, keepdims=True))

    # Gentle pelvic pigment-edge smoothing (preserves bust/nipples completely!)
    f_rgb = rgb_np.astype(np.float32)
    blue_m = np.clip((f_rgb[..., 2] - np.maximum(f_rgb[..., 0], f_rgb[..., 1])) / 40.0, 0.0, 1.0)
    gy_b, gx_b = np.gradient(cv2.GaussianBlur(blue_m, (0, 0), 5.0))
    blue_edge = np.clip(np.hypot(gx_b, gy_b) * 20.0, 0.0, 1.0)
    pelvic_band = np.zeros((h, w), dtype=np.float32)
    pelvic_band[max(0, int(round(y0 + 0.42 * bh))):min(h, int(round(y0 + 0.65 * bh))), :] = 1.0
    seam_w = cv2.GaussianBlur(blue_edge * pelvic_band, (0, 0), 6.0)[..., None]
    if float(seam_w.max()) > 0.02:
        seam_w = np.clip(seam_w * 2.5, 0.0, 0.90)
        fused_soft = cv2.GaussianBlur(fused, (0, 0), 13.0)
        fused_soft /= np.maximum(1e-6, np.linalg.norm(fused_soft, axis=-1, keepdims=True))
        fused = fused * (1.0 - seam_w) + fused_soft * seam_w
        fused /= np.maximum(1e-6, np.linalg.norm(fused, axis=-1, keepdims=True))

    return fused.astype(np.float32)


def main() -> None:
    t0 = time.time()
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    est = LotusNormalEstimator()

    audit_all = {}
    panels_n = []
    panels_d = []
    for vn in VIEWS:
        vp = VIEWS_DIR / f"{vn}.png"
        mp = MAPS_DIR / f"{vn}_mask.png"
        npth = MAPS_DIR / f"{vn}_normal.png"
        dpth = MAPS_DIR / f"{vn}_depth.png"

        rgb_4k = np.asarray(Image.open(vp).convert("RGB"), dtype=np.uint8)
        rgb = cv2.resize(rgb_4k, (MAP_W, MAP_H), interpolation=cv2.INTER_AREA)

        # 1. Clean un-webbed mask extracted at full 4K -> 2218x3328
        m4 = extract_foreground_mask(rgb_4k)
        mask = cv2.resize(m4.astype(np.uint8) * 255, (MAP_W, MAP_H), interpolation=cv2.INTER_AREA) > 140
        ncc, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        mask = lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
        Image.fromarray((mask.astype(np.uint8) * 255)).save(mp)
        wrep = audit_mask_webbing(rgb, mask)

        tv = time.time()
        if npth.is_file():
            n_rgb = np.array(Image.open(npth).convert("RGB"), dtype=np.uint8, copy=True)
            n_rgb[~mask] = 0
            Image.fromarray(n_rgb).save(npth)
        else:
            n = predict_multiscale_10view(est, rgb, mask, vn)
            n_rgb = np.clip((n + 1.0) * 127.5, 0, 255).astype(np.uint8)
            n_rgb[~mask] = 0
            Image.fromarray(n_rgb).save(npth)

        n_cam = decode_normal_map(n_rgb, blur_sigma=0.22)
        _, d_u8 = integrate_normal_guided_depth(
            n_cam, mask, macro_depth=None, solve_max_side=2218, macro_weight=1.2e-4, min_nz=0.18, max_slope=4.5, occlusion_aware=True
        )
        Image.fromarray(np.stack([d_u8, d_u8, d_u8], axis=-1)).save(dpth)

        na = audit_reference_normals(rgb, n_rgb, mask, px_per_mm=1.75)
        da = audit_reference_depth(d_u8, mask, ref_normal_rgb=n_rgb, px_per_mm=1.75)
        audit_all[vn] = {"webbing": wrep, "normal_audit": na, "depth_audit": da}
        print(
            f"[{vn:10s}] {time.time()-tv:.1f}s | webbed={wrep['pocket_count']} | "
            f"seam={na['tile_seam_audit']['max_row_spike_ratio']:.2f}x | "
            f"depth_corr={da.get('slope_corr_mean')}",
            flush=True,
        )
        tn = cv2.resize(n_rgb, (300, 450), interpolation=cv2.INTER_AREA)
        td = cv2.resize(np.stack([d_u8, d_u8, d_u8], axis=-1), (300, 450), interpolation=cv2.INTER_AREA)
        for t in (tn, td):
            cv2.rectangle(t, (0, 424), (300, 450), (16, 18, 22), -1)
            cv2.putText(t, vn, (8, 443), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 235, 190), 1, cv2.LINE_AA)
        panels_n.append(tn)
        panels_d.append(td)

    (MAPS_DIR / "maps_audit.json").write_text(json.dumps(audit_all, indent=2), encoding="utf-8")
    Image.fromarray(np.vstack([np.hstack(panels_n[:5]), np.hstack(panels_n[5:])])).save(ART / "mara_makehuman_10view_normals.png")
    Image.fromarray(np.vstack([np.hstack(panels_d[:5]), np.hstack(panels_d[5:])])).save(ART / "mara_makehuman_10view_depth.png")
    print(f"DONE all 10 views maps in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
