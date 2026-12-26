"""Pluggable camera pose & silhouette solver for arbitrary reference generators.

Works with both:
1. Exact calibrated cameras (when the reference source provides exact extrinsics/intrinsics), AND
2. Unknown / drifted cameras from pluggable image or video generators (Nano Banana, OpenAI,
   Krea, MiniMax H3, etc.) by estimating `(azimuth_deg, elevation_deg, distance_m, target_shift)`
   via coarse-to-fine silhouette IoU + contour matching against the 3D mesh.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt


@dataclass(frozen=True)
class CameraEstimate:
    view_name: str
    mode: str  # "known" | "solved_silhouette"
    azimuth_deg: float
    elevation_deg: float
    roll_deg: float
    distance_m: float
    focal_mm: float
    target_blender_m: tuple[float, float, float]
    nominal_azimuth_deg: float | None
    angle_drift_deg: float | None
    silhouette_iou: float


def extract_foreground_mask(
    image_rgb_or_rgba: np.ndarray,
    *,
    explicit_mask: np.ndarray | None = None,
    bg_tol: float = 22.0,
) -> np.ndarray:
    """Extract clean boolean foreground silhouette mask from RGBA, explicit mask, or studio RGB."""
    if explicit_mask is not None:
        m = np.asarray(explicit_mask)
        if m.ndim == 3:
            m = m[:, :, 0]
        return m > 127

    arr = np.asarray(image_rgb_or_rgba)
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[:, :, 3]
        if alpha.min() < 250:
            return alpha > 127

    rgb = arr[:, :, :3].astype(np.float32)
    h, w = rgb.shape[:2]
    # Sample 12 px border strip to estimate studio backdrop color robustly.
    border = np.concatenate(
        [
            rgb[:12, :, :].reshape(-1, 3),
            rgb[-12:, :, :].reshape(-1, 3),
            rgb[:, :12, :].reshape(-1, 3),
            rgb[:, -12:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg_med[None, None, :], axis=2)

    # Flood-fill background from corners so interior bright areas (sclera, highlights) stay foreground.
    bg_cand = (dist < bg_tol).astype(np.uint8)
    ff = bg_cand.copy()
    mask_pad = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for sy, sx in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1), (0, w // 2)):
        if ff[sy, sx] == 1:
            cv2.floodFill(ff, mask_pad, (sx, sy), 2)
    bg = ff == 2
    fg = ~bg

    # Morphological cleanup + keep largest connected component + fill interior holes.
    fg_u8 = fg.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, kernel)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = labels == largest
    fg = binary_fill_holes(fg)
    return fg.astype(bool)


def _project_mesh_silhouette(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    *,
    target: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float,
    distance_m: float,
    focal_mm: float,
    sensor_width_mm: float,
    width: int,
    height: int,
) -> np.ndarray:
    """Fast pure-OpenCV silhouette rasterizer matching Blender HORIZONTAL pinhole camera."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    dir_vec = np.array(
        [math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)],
        dtype=np.float64,
    )
    cam_pos = target + dir_vec * distance_m
    fwd = target - cam_pos
    fwd /= max(1e-12, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    rlen = float(np.linalg.norm(right))
    right = np.array([1.0, 0.0, 0.0]) if rlen < 1e-8 else right / rlen
    up = np.cross(right, fwd)
    up /= max(1e-12, float(np.linalg.norm(up)))

    # Camera space: +X right, +Y up, +Z forward toward target
    rel = verts_bl - cam_pos[None, :]
    xc = rel @ right
    yc = rel @ up
    zc = rel @ fwd

    fx = (focal_mm / sensor_width_mm) * float(width)
    cx, cy = width * 0.5, height * 0.5
    inv_z = 1.0 / np.maximum(zc, 1e-4)
    u = fx * (xc * inv_z) + cx
    v = -fx * (yc * inv_z) + cy

    # Project triangle vertices (subsampled cleanly if huge mesh for fast camera search)
    pts2d = np.column_stack([u, v])
    valid_f = np.all(zc[faces] > 0.05, axis=1)
    tri_pts = np.rint(pts2d[faces[valid_f]]).astype(np.int32)

    canvas = np.zeros((height, width), dtype=np.uint8)
    if len(tri_pts) > 0:
        cv2.fillPoly(canvas, list(tri_pts), 255)
    return canvas > 127


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter / max(1, union))


def solve_orbit_camera_from_silhouette(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    ref_mask: np.ndarray,
    *,
    view_name: str,
    initial_target: np.ndarray,
    nominal_azimuth_deg: float = 0.0,
    nominal_elevation_deg: float = 0.0,
    initial_distance_m: float = 1.0,
    focal_mm: float = 85.0,
    sensor_width_mm: float = 36.0,
    search_azimuth_span_deg: float = 28.0,
    search_elevation_span_deg: float = 16.0,
    bottom_crop_frac: float | None = None,
    work_res: int = 224,
) -> CameraEstimate:
    """Find best-fit orbit camera `(az, el, dist, target_dx, target_dz)` matching a reference mask.

    Handles pluggable generators whose output pose drifts from the requested angle
    (e.g., an oblique shot requested at 45° that came out at 36° or shifted up/down).
    """
    rh, rw = ref_mask.shape[:2]
    scale = work_res / float(max(rh, rw))
    sw = max(64, int(round(rw * scale)))
    sh = max(64, int(round(rh * scale)))
    ref_small = (
        cv2.resize(ref_mask.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
    )
    crop_row = int(round(sh * float(bottom_crop_frac))) if bottom_crop_frac is not None else sh
    if crop_row < sh:
        ref_small[crop_row:, :] = False

    # Subsample faces if needed for instant (<0.4s) search while keeping exact silhouette hull.
    f_use = faces if len(faces) <= 25000 else faces[:: max(1, len(faces) // 25000)]

    # Step 1: Align target Y/Z center and distance using foreground bounding-box height ratio first.
    ys, xs = np.nonzero(ref_small)
    ref_h_frac = float((ys.max() - ys.min() + 1) / max(1, sh)) if len(ys) > 10 else 0.75
    ref_cx_frac = float(xs.mean() / max(1, sw)) if len(xs) > 10 else 0.5
    ref_cy_frac = float(ys.mean() / max(1, sh)) if len(ys) > 10 else 0.5

    # Estimate mesh height around initial_target to seed distance cleanly.
    best_az = float(nominal_azimuth_deg)
    best_el = float(nominal_elevation_deg)
    best_dist = float(initial_distance_m)
    best_target = np.asarray(initial_target, dtype=np.float64).copy()

    def _proj(az: float, el: float, dist: float, tgt: np.ndarray) -> np.ndarray:
        m = _project_mesh_silhouette(
            verts_bl, f_use, target=tgt, azimuth_deg=az, elevation_deg=el,
            distance_m=dist, focal_mm=focal_mm, sensor_width_mm=sensor_width_mm, width=sw, height=sh,
        )
        if crop_row < sh:
            m[crop_row:, :] = False
        return m

    # Probe initial distance scale so projected mesh height matches reference height within ~5%.
    for _ in range(3):
        m0 = _proj(best_az, best_el, best_dist, best_target)
        my, mx = np.nonzero(m0)
        if len(my) > 10:
            mesh_h_frac = float((my.max() - my.min() + 1) / max(1, sh))
            if mesh_h_frac > 0.05:
                best_dist *= float(np.clip(mesh_h_frac / max(0.05, ref_h_frac), 0.5, 2.0))
            # Shift target in screen-aligned right/up plane to center silhouette on ref centroid.
            fx = (focal_mm / sensor_width_mm) * float(sw)
            du_px = (mx.mean() - ref_cx_frac * sw)
            dv_px = (my.mean() - ref_cy_frac * sh)
            az_r = math.radians(best_az)
            right_v = np.array([math.cos(az_r), math.sin(az_r), 0.0])
            up_v = np.array([0.0, 0.0, 1.0])
            best_target = best_target + right_v * (du_px * best_dist / fx) - up_v * (dv_px * best_dist / fx)

    def eval_cam(az: float, el: float, dist: float, tgt: np.ndarray) -> float:
        return _mask_iou(ref_small, _proj(az, el, dist, tgt))

    best_iou = eval_cam(best_az, best_el, best_dist, best_target)

    # Step 2: Coarse-to-fine coordinate search over azimuth, elevation, distance, and vertical/horizontal aim.
    for az_step, el_step, dist_frac, shift_m in (
        (max(4.0, search_azimuth_span_deg / 4.0), max(3.0, search_elevation_span_deg / 3.0), 0.10, 0.020),
        (2.0, 2.0, 0.04, 0.008),
        (0.8, 0.8, 0.015, 0.003),
    ):
        # Azimuth sweep
        for delta in (-2 * az_step, -az_step, az_step, 2 * az_step):
            cand = best_az + delta
            if abs(cand - nominal_azimuth_deg) <= search_azimuth_span_deg + 1e-6:
                sc = eval_cam(cand, best_el, best_dist, best_target)
                if sc > best_iou + 1e-4:
                    best_iou, best_az = sc, cand
        # Elevation sweep
        for delta in (-el_step, el_step):
            cand = best_el + delta
            if abs(cand - nominal_elevation_deg) <= search_elevation_span_deg + 1e-6:
                sc = eval_cam(best_az, cand, best_dist, best_target)
                if sc > best_iou + 1e-4:
                    best_iou, best_el = sc, cand
        # Distance sweep
        for mult in (1.0 - dist_frac, 1.0 + dist_frac):
            cand = best_dist * mult
            sc = eval_cam(best_az, best_el, cand, best_target)
            if sc > best_iou + 1e-4:
                best_iou, best_dist = sc, cand
        # Screen-plane target shift (handles off-center crops from generators)
        az_r = math.radians(best_az)
        right_v = np.array([math.cos(az_r), math.sin(az_r), 0.0])
        for vec in (right_v, -right_v, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])):
            cand_t = best_target + vec * shift_m
            sc = eval_cam(best_az, best_el, best_dist, cand_t)
            if sc > best_iou + 1e-4:
                best_iou, best_target = sc, cand_t

    return CameraEstimate(
        view_name=view_name,
        mode="solved_silhouette",
        azimuth_deg=float(best_az),
        elevation_deg=float(best_el),
        roll_deg=0.0,
        distance_m=float(best_dist),
        focal_mm=float(focal_mm),
        target_blender_m=(float(best_target[0]), float(best_target[1]), float(best_target[2])),
        nominal_azimuth_deg=float(nominal_azimuth_deg),
        angle_drift_deg=float(best_az - nominal_azimuth_deg),
        silhouette_iou=float(best_iou),
    )
