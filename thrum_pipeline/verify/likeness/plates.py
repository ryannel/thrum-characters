"""Honest 1:1 visual diagnostic plate generator for the Likeness & Realism Suite.

Produces high-resolution inspection plates showing:
- Reference photo | Lit Render (matched camera) | Clay Render | Cyan/Magenta Contour & 729-Landmark Overlay | 50/50 Checkerboard Wipe
- Dedicated Ear & Micro-Detail crops + live numeric scorecard right on the plate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .metrics import _mask_boundary


def _make_contour_overlay(
    ref_rgb: np.ndarray,
    ref_mask: np.ndarray,
    render_mask: np.ndarray,
    glr_result: dict[str, Any] | None = None,
) -> np.ndarray:
    """Draw Ref silhouette (Cyan) vs Render silhouette (Magenta) + GLR landmark error vectors."""
    base = (ref_rgb[:, :, :3].astype(np.float32) * 0.45).astype(np.uint8)
    rb = _mask_boundary(ref_mask)
    cb = _mask_boundary(render_mask)
    if cb.shape != rb.shape:
        cb = cv2.resize(cb.astype(np.uint8) * 255, (rb.shape[1], rb.shape[0]), interpolation=cv2.INTER_NEAREST) > 127

    # Thicken 1px contours to 2px for crisp readability at full scale
    k = np.ones((3, 3), np.uint8)
    rb_t = cv2.dilate(rb.astype(np.uint8), k) > 0
    cb_t = cv2.dilate(cb.astype(np.uint8), k) > 0
    base[rb_t] = (0, 235, 255)      # Cyan = Reference
    base[cb_t] = (255, 60, 210)     # Magenta = 3D Render
    both = rb_t & cb_t
    base[both] = (140, 255, 160)    # Mint green = exact contour overlap

    if glr_result and glr_result.get("detected"):
        ref_pts = glr_result["_ref_coords"]
        ren_pts = glr_result["_render_coords"]
        regions = glr_result["_regions"]
        # Draw key feature landmark error vectors (eyes, brows, nose, lips, ears, chin)
        draw_groups = ("brows", "nose", "lips", "chin", "ears", "eyelids")
        for g in draw_groups:
            idx = regions.get(g, np.array([], dtype=int))
            step = max(1, len(idx) // 18)
            for i in idx[::step]:
                p1 = (int(round(ref_pts[i, 0])), int(round(ref_pts[i, 1])))
                p2 = (int(round(ren_pts[i, 0])), int(round(ren_pts[i, 1])))
                color = (255, 220, 60) if g == "ears" else (255, 110, 90)
                cv2.line(base, p1, p2, color, 1, cv2.LINE_AA)
                cv2.circle(base, p1, 2, (0, 235, 255), -1)
                cv2.circle(base, p2, 2, (255, 60, 210), -1)
    return base


def _make_checker_wipe(ref_rgb: np.ndarray, render_rgb: np.ndarray, tiles: int = 8) -> np.ndarray:
    h, w = ref_rgb.shape[:2]
    ren = cv2.resize(render_rgb[:, :, :3], (w, h), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:h, 0:w]
    cell = max(16, min(h, w) // tiles)
    chk = ((xx // cell) + (yy // cell)) % 2 == 0
    out = np.where(chk[:, :, None], ref_rgb[:, :, :3], ren)
    return out.astype(np.uint8)


def save_view_diagnostic_plate(
    out_path: Path,
    *,
    subject_label: str,
    view_name: str,
    ref_rgb: np.ndarray,
    lit_rgb: np.ndarray,
    clay_rgb: np.ndarray,
    ref_mask: np.ndarray,
    render_mask: np.ndarray,
    view_report: dict[str, Any],
    glr_result: dict[str, Any] | None = None,
    tile_size: int = 512,
) -> Path:
    """Save a crisp 5-column diagnostic plate with metrics strip for one view."""
    h, w = ref_rgb.shape[:2]
    lit_fit = cv2.resize(lit_rgb[:, :, :3], (w, h), interpolation=cv2.INTER_AREA)
    clay_fit = cv2.resize(clay_rgb[:, :, :3], (w, h), interpolation=cv2.INTER_AREA)
    overlay = _make_contour_overlay(ref_rgb, ref_mask, render_mask, glr_result)
    checker = _make_checker_wipe(ref_rgb, lit_fit, tiles=8)

    panels = [
        ("1. Reference", ref_rgb[:, :, :3]),
        ("2. Render (Lit)", lit_fit),
        ("3. Render (Clay)", clay_fit),
        ("4. Contours (Cyan=Ref, Mag=3D)", overlay),
        ("5. Checker Wipe", checker),
    ]

    aspect = h / float(max(1, w))
    tw = tile_size
    th = int(round(tile_size * aspect))
    footer_h = 84
    canvas = Image.new("RGB", (tw * len(panels), th + footer_h), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)

    for idx, (title, arr) in enumerate(panels):
        im = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
        x0 = idx * tw
        canvas.paste(im, (x0, 0))
        draw.rectangle([x0 + 6, 6, x0 + 275, 28], fill=(12, 14, 18))
        draw.text((x0 + 12, 11), title, fill=(240, 240, 244))

    # Metrics summary footer
    sil = view_report.get("silhouette", {})
    lm = view_report.get("landmarks", {})
    surf = view_report.get("surface", {})
    ear = view_report.get("ear", {})
    ident = view_report.get("identity", {})
    cam = view_report.get("camera", {})

    line1 = (
        f"{subject_label} | view={view_name} | cam_az={cam.get('azimuth_deg', 0):.1f}° "
        f"(drift={cam.get('angle_drift_deg', 0) or 0:+.1f}°) | "
        f"Sil IoU={sil.get('iou', 0):.3f} | Contour p90={sil.get('contour_p90_pct_h', 0):.2f}%H "
        f"({sil.get('contour_p90_mm', 'n/a')} mm)"
    )
    line2 = (
        f"GLR729 med={lm.get('overall_shape_median_mm', 'n/a')} mm p90={lm.get('overall_shape_p90_mm', 'n/a')} mm | "
        f"Ear med={ear.get('glr_ear_shape_median_mm', ear.get('profile_ear_ssim', 'n/a'))} | "
        f"Sharpness fine={surf.get('fine_sharpness_ratio_median', 'n/a')} meso={surf.get('meso_sharpness_ratio_median', 'n/a')} | "
        f"Identity={ident.get('perceptual_score', 'n/a')} | PASSED={view_report.get('passed')}"
    )
    biases = lm.get("proportion_biases_mm", {})
    line3 = (
        f"Biases (mm): cheek={biases.get('cheek_width_delta_mm', 'n/a')}  "
        f"chin={biases.get('chin_width_delta_mm', 'n/a')}  "
        f"nose={biases.get('nose_width_delta_mm', 'n/a')}  "
        f"brow_h={biases.get('brow_height_delta_mm', 'n/a')}  "
        f"eye_h={biases.get('eyelid_height_delta_mm', 'n/a')}  "
        f"lip_h={biases.get('lip_height_delta_mm', 'n/a')}  "
        f"ear_span={biases.get('ear_span_delta_mm', 'n/a')}"
    )
    status_col = (110, 235, 145) if view_report.get("passed") else (255, 105, 95)
    draw.text((14, th + 10), line1, fill=(235, 238, 244))
    draw.text((14, th + 34), line2, fill=status_col)
    draw.text((14, th + 58), line3, fill=(195, 202, 215))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path
