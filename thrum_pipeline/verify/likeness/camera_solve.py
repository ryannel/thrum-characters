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
        arr_ref = np.asarray(image_rgb_or_rgba)
        ref_h, ref_w = int(arr_ref.shape[0]), int(arr_ref.shape[1])
        m = np.asarray(explicit_mask)
        if m.dtype == bool:
            out_m = m
        else:
            if m.ndim == 3:
                m = m[:, :, :3].max(axis=2)
            # Support both binary/alpha [0, 255] masks and multi-class semantic masks on black background
            corners = np.array([m[0, 0], m[0, -1], m[-1, 0], m[-1, -1]], dtype=np.float32)
            mid_frac = float(((m > 15) & (m < 240)).mean())
            out_m = (m > 15) if (float(np.median(corners)) < 10.0 and mid_frac > 0.05) else (m > 127)
        if out_m.shape[:2] != (ref_h, ref_w):
            out_m = cv2.resize(out_m.astype(np.uint8) * 255, (ref_w, ref_h), interpolation=cv2.INTER_NEAREST) > 127
        return out_m

    arr = np.asarray(image_rgb_or_rgba)
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[:, :, 3]
        if alpha.min() < 250:
            return alpha > 127

    rgb = arr[:, :, :3].astype(np.float32)
    h, w = rgb.shape[:2]
    # Fit a robust per-channel linear studio-backdrop plane from the top/left/right border strips
    # so horizontal/vertical studio lighting gradients (vignetting) never leak into the foreground mask!
    by_l, bx_l = np.mgrid[0 : int(h * 0.85), 0:10]
    by_r, bx_r = np.mgrid[0 : int(h * 0.85), max(0, w - 10) : w]
    by_t, bx_t = np.mgrid[0:10, 0:w]
    xs_b = np.concatenate([bx_l.ravel(), bx_r.ravel(), bx_t.ravel()]).astype(np.float32) / max(1, w)
    ys_b = np.concatenate([by_l.ravel(), by_r.ravel(), by_t.ravel()]).astype(np.float32) / max(1, h)
    cols_b = np.concatenate(
        [
            rgb[: int(h * 0.85), :10, :].reshape(-1, 3),
            rgb[: int(h * 0.85), max(0, w - 10) :, :].reshape(-1, 3),
            rgb[:10, :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    # Trim outlier border pixels (e.g. if shoulders touch lower side strip) using median distance
    med0 = np.median(cols_b, axis=0)
    inlier = np.linalg.norm(cols_b - med0[None, :], axis=1) < 42.0
    if int(inlier.sum()) >= 30:
        A = np.column_stack([xs_b[inlier], ys_b[inlier], np.ones(int(inlier.sum()), dtype=np.float32)])
        coef, _, _, _ = np.linalg.lstsq(A, cols_b[inlier], rcond=None)
        gy, gx = np.mgrid[0:h, 0:w]
        bg_model = (
            (gx.astype(np.float32) / max(1, w))[:, :, None] * coef[0][None, None, :]
            + (gy.astype(np.float32) / max(1, h))[:, :, None] * coef[1][None, None, :]
            + coef[2][None, None, :]
        )
    else:
        bg_model = np.broadcast_to(med0[None, None, :], rgb.shape)

    dist = np.linalg.norm(rgb - bg_model, axis=2)

    # Flood-fill background from all border background pixels so gradient backdrops clear completely
    # while interior highlights (sclera, forehead sheen) stay foreground.
    # On bright neutral studio backdrops, also allow anti-aliased neutral shadow pinches between
    # fingers (high luma, low chroma) so narrow finger gaps never get blocked and webbed together.
    bg_med_luma = float(0.299 * med0[0] + 0.587 * med0[1] + 0.114 * med0[2])
    bg_med_chroma = float(med0.max() - med0.min())
    is_bright_neutral_bg = bg_med_luma > 200.0 and bg_med_chroma < 22.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    bg_cand_bool = dist < bg_tol
    if is_bright_neutral_bg:
        # Note: a neutral grey shadow drop of 35 luma levels has 3-channel Euclidean dist 35*sqrt(3)=60.6
        soft_tol = max(float(bg_tol) * 2.8, 64.0)
        bg_cand_bool = bg_cand_bool | ((dist < soft_tol) & (luma > 215.0) & (chroma < 26.0))

    bg_cand = bg_cand_bool.astype(np.uint8)
    ff = bg_cand.copy()
    mask_pad = np.zeros((h + 2, w + 2), dtype=np.uint8)
    seeds: list[tuple[int, int]] = []
    for sx in range(0, w, max(1, w // 16)):
        seeds.append((0, sx))
    for sy in range(0, h, max(1, h // 16)):
        seeds.append((sy, 0))
        seeds.append((sy, w - 1))
    seeds.extend([(0, w - 1), (h - 1, 0), (h - 1, w - 1)])
    for sy, sx in seeds:
        if ff[sy, sx] == 1:
            cv2.floodFill(ff, mask_pad, (sx, sy), 2)
    bg = ff == 2
    fg = ~bg

    # Also punch out any pinched-off interior studio-backdrop pockets (e.g. bright white triangles
    # enclosed when two fingertips or limbs nearly touch) while keeping tiny catchlights/sclera filled.
    max_speckle_px = max(24, int(round(h * w * 2.0e-5)))
    if is_bright_neutral_bg:
        enclosed_bg = fg & (dist < max(float(bg_tol) * 1.45, 34.0)) & (luma > 224.0) & (chroma < 22.0)
        if np.any(enclosed_bg):
            n_eb, eb_lbl, eb_st, _ = cv2.connectedComponentsWithStats(enclosed_bg.astype(np.uint8), connectivity=4)
            for cid in range(1, n_eb):
                if int(eb_st[cid, cv2.CC_STAT_AREA]) > max_speckle_px:
                    fg[eb_lbl == cid] = False

    # Keep largest connected foreground component WITHOUT MORPH_CLOSE (which welds narrow gaps
    # between fingers/toes together!). Only fill tiny interior speckle holes (e.g. eye catchlights)
    # rather than blanket binary_fill_holes (which seals pinched finger gaps or arm-torso loops).
    fg_u8 = fg.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = labels == largest

    # Selectively fill tiny interior holes (<= 0.002% of frame or non-backdrop catchlights),
    # while keeping genuine studio-backdrop pockets (pinched finger/arm/leg gaps) open!
    inv_u8 = (~fg).astype(np.uint8)
    n_h, h_lbl, h_st, _ = cv2.connectedComponentsWithStats(inv_u8, connectivity=4)
    if n_h > 2:
        border_ids = set(np.unique(np.concatenate([
            h_lbl[0, :], h_lbl[-1, :], h_lbl[:, 0], h_lbl[:, -1]
        ])).tolist())
        for cid in range(1, n_h):
            if cid in border_ids:
                continue
            area_px = int(h_st[cid, cv2.CC_STAT_AREA])
            cmask = h_lbl == cid
            med_d = float(np.median(dist[cmask]))
            if area_px <= max_speckle_px or med_d > float(bg_tol) * 1.45:
                fg[cmask] = True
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
