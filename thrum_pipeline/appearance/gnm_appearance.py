"""Stage 5 calibrated appearance pipeline for Google GNM Body v4 (`[0, 1]^2` UVs).

Generates power-of-two (`<= 2048x2048`) PBR texture suites tailored directly to
GNM Body v4's native `[0, 1]^2` UV layouts and 53 anatomical vertex groups:
1. Multi-view delit photographic face albedo projection onto `Body` (`SKIN`) using
   fitted GNM Prediction camera poses + view-angle cosine^3 weighting + harmonic
   delighting + seamless neutral-undertone neck/ear/body completion.
2. Regional physical-mm micro-skin normal, cavity, and roughness maps modulated by
   GNM's anatomical vertex groups (T-zone oiliness, cheek satin grain, vertical lip
   micro-creases, fine orbital skin, dark interior `mouth_sock`, matte body dermis).
3. Exact optical iris/limbus/sclera eye textures aligned to GNM's `(0.5, 0.5)` UV
   center (`pupil r=0.050`, `iris r=0.185`, `sclera r=0.461`).
4. Rasterized vertex-group-exact teeth/gums and papillae tongue textures.

Runs 100% locally and offline (`THRUM_OFFLINE=1`) using NumPy, SciPy, and Pillow.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial.transform import Rotation

from ..gnm.body_adapter import GNMBodyAdapter, GNMPartMesh
from ..receipts import atomic_write_json, sha256_file
from .skin_eye_study import _periodic_value_noise


def _rasterize_part_attribute_uv(
    part: GNMPartMesh,
    vertex_values: np.ndarray,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize per-vertex scalar or multi-channel attribute into `[0, 1]^2` UV image.

    Returns `(image, coverage_mask)` where `image` has shape `(size, size, C)` (or `(size, size)`
    for scalar) and `coverage_mask` is boolean `(size, size)`. UV origin `(0, 0)` maps to
    image bottom-left (OpenGL / Blender convention: `row = (1 - v) * (size - 1)`).
    """
    vals = np.asarray(vertex_values, dtype=np.float64)
    scalar = vals.ndim == 1
    if scalar:
        vals = vals[:, None]
    channels = vals.shape[1]

    out = np.zeros((size, size, channels), dtype=np.float64)
    wsum = np.zeros((size, size), dtype=np.float64)

    # Split each quad into two triangles: (0, 1, 2) and (0, 2, 3)
    tri_idx = np.concatenate([part.quads[:, [0, 1, 2]], part.quads[:, [0, 2, 3]]], axis=0)
    tri_uv = np.concatenate([part.quad_uvs[:, [0, 1, 2], :], part.quad_uvs[:, [0, 2, 3], :]], axis=0)

    # Convert UVs to pixel coordinates: x in [0, size-1], y_img = (1 - v) * (size - 1)
    px = tri_uv[:, :, 0] * (size - 1)
    py = (1.0 - tri_uv[:, :, 1]) * (size - 1)

    for ti in range(len(tri_idx)):
        x0, x1, x2 = px[ti, 0], px[ti, 1], px[ti, 2]
        y0, y1, y2 = py[ti, 0], py[ti, 1], py[ti, 2]

        xmin = max(0, int(np.floor(min(x0, x1, x2))))
        xmax = min(size - 1, int(np.ceil(max(x0, x1, x2))))
        ymin = max(0, int(np.floor(min(y0, y1, y2))))
        ymax = min(size - 1, int(np.ceil(max(y0, y1, y2))))
        if xmax < xmin or ymax < ymin:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-10:
            continue
        inv_d = 1.0 / denom

        xs = np.arange(xmin, xmax + 1, dtype=np.float64)[None, :]
        ys = np.arange(ymin, ymax + 1, dtype=np.float64)[:, None]

        l0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) * inv_d
        l1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) * inv_d
        l2 = 1.0 - l0 - l1

        inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if not np.any(inside):
            continue

        v0, v1, v2 = vals[tri_idx[ti, 0]], vals[tri_idx[ti, 1]], vals[tri_idx[ti, 2]]
        interp = (
            l0[inside, None] * v0[None, :]
            + l1[inside, None] * v1[None, :]
            + l2[inside, None] * v2[None, :]
        )
        rr, cc = np.nonzero(inside)
        rr = rr + ymin
        cc = cc + xmin
        out[rr, cc] += interp
        wsum[rr, cc] += 1.0

    cov = wsum > 0.0
    out[cov] /= wsum[cov, None]
    if scalar:
        return out[:, :, 0], cov
    return out, cov


def _dilate_uv_gutter(img: np.ndarray, mask: np.ndarray, max_dist: int = 16) -> np.ndarray:
    """Fill UV seam gutters cleanly from nearest covered texel to eliminate mipmap bleed."""
    if np.all(mask):
        return img
    dist, indices = distance_transform_edt(~mask, return_indices=True)
    filled = img.copy()
    gutter = (~mask) & (dist <= max_dist)
    if img.ndim == 2:
        filled[gutter] = img[indices[0][gutter], indices[1][gutter]]
    else:
        filled[gutter] = img[indices[0][gutter], indices[1][gutter]]
    return filled


def _compute_vertex_normals(vertices: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Smooth area-weighted vertex normals for a quad mesh."""
    v0 = vertices[quads[:, 0]]
    v1 = vertices[quads[:, 1]]
    v2 = vertices[quads[:, 2]]
    v3 = vertices[quads[:, 3]]
    n1 = np.cross(v1 - v0, v2 - v0)
    n2 = np.cross(v2 - v0, v3 - v0)
    fn = n1 + n2
    vnorm = np.zeros_like(vertices, dtype=np.float64)
    for c in range(4):
        np.add.at(vnorm, quads[:, c], fn)
    lens = np.linalg.norm(vnorm, axis=1, keepdims=True)
    return vnorm / np.maximum(lens, 1e-12)


def project_multiview_delit_albedo(
    adapter: GNMBodyAdapter,
    body_part: GNMPartMesh,
    *,
    image_paths: list[Path],
    head_rotations: np.ndarray,
    head_translations: np.ndarray,
    head_identity: np.ndarray | None = None,
    body_identity: np.ndarray | None = None,
    projected_uv_px: np.ndarray | None = None,
    posed_cam_vertices: np.ndarray | None = None,
    fit_image_wh: tuple[int, int] | None = None,
    size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Project multi-view portraits onto GNM `Body` `[0,1]^2` UV space with delighting.

    When `projected_uv_px` and `posed_cam_vertices` from `GNM Prediction` are supplied,
    samples directly at the exact sub-pixel camera projections produced by the fitter
    (with camera-space normals and Z-buffer self-occlusion rejection), removes smooth
    illumination bias via a normal-based harmonic fit, and seamlessly extends the matched
    skin undertone across the cranium, neck, and full body.
    """
    verts_all, _ = adapter.evaluate_neutral(body_identity)
    body_verts = verts_all[body_part.vertex_indices]
    body_normals = _compute_vertex_normals(body_verts, body_part.quads)

    head_matched, body_matched_global = adapter.compute_head_correspondence()
    global_to_local = np.full(adapter.num_vertices, -1, dtype=np.int32)
    global_to_local[body_part.vertex_indices] = np.arange(len(body_part.vertex_indices), dtype=np.int32)

    valid_body_local = global_to_local[body_matched_global]
    in_body = valid_body_local >= 0
    head_matched = head_matched[in_body]
    body_local = valid_body_local[in_body]

    head_npz = np.load(adapter.npz_path.parent / "gnm_head_v4.npz", allow_pickle=True)
    h_quads = np.asarray(head_npz["quads"], dtype=np.int32)
    h_verts = np.asarray(head_npz["template_vertex_positions"], dtype=np.float64)
    if head_identity is not None:
        h_verts = h_verts + np.tensordot(
            np.asarray(head_identity, dtype=np.float64),
            np.asarray(head_npz["vertex_identity_basis"], dtype=np.float64),
            axes=(0, 0),
        )
    accum_rgb = np.zeros((len(body_part.vertices), 3), dtype=np.float64)
    accum_w = np.zeros((len(body_part.vertices),), dtype=np.float64)

    # Project onto interior face (`hockey_mask` minus mouth_sock and eye_sockets) for clean skin.
    vi = body_part.vertex_indices
    face_mask_local = (
        (adapter.vertex_groups["hockey_mask"][vi] > 0.5)
        & (adapter.vertex_groups["mouth_sock"][vi] < 0.5)
        & (adapter.vertex_groups["eye_sockets"][vi] < 0.5)
    )

    n_views = min(len(image_paths), len(head_rotations), len(head_translations))
    for vi_idx in range(n_views):
        img = Image.open(image_paths[vi_idx]).convert("RGB")
        if fit_image_wh is not None and img.size != (int(fit_image_wh[0]), int(fit_image_wh[1])):
            img = img.resize((int(fit_image_wh[0]), int(fit_image_wh[1])), Image.Resampling.LANCZOS)
        rgb = np.asarray(img, dtype=np.float64) / 255.0
        lin_rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        ih, iw = rgb.shape[:2]

        if projected_uv_px is not None and posed_cam_vertices is not None:
            pts_cam_full = np.asarray(posed_cam_vertices[vi_idx], dtype=np.float64)
            nrm_cam_full = _compute_vertex_normals(pts_cam_full, h_quads)
            pts_cam = pts_cam_full[head_matched]
            nrm_cam = nrm_cam_full[head_matched]
            uv_px = np.asarray(projected_uv_px[vi_idx], dtype=np.float64)[head_matched]
            u_px = uv_px[:, 0]
            v_px = uv_px[:, 1]
            # OpenCV camera convention in GNM Camera: +Z forward into scene, camera at origin.
            depth = pts_cam[:, 2]
            valid_z = depth > 0.05
        else:
            focal = float(max(ih, iw))
            cx, cy = iw * 0.5, ih * 0.5
            rvec = np.asarray(head_rotations[vi_idx, 0], dtype=np.float64)
            tvec = np.asarray(head_translations[vi_idx], dtype=np.float64)
            rmat = Rotation.from_rotvec(rvec).as_matrix()
            pts_cam = h_verts[head_matched] @ rmat.T + tvec[None, :]
            nrm_cam = body_normals[body_local] @ rmat.T
            z_sign = -1.0 if np.median(pts_cam[:, 2]) < 0.0 else 1.0
            depth = pts_cam[:, 2] * z_sign
            valid_z = depth > 0.05
            u_px = focal * (pts_cam[:, 0] / np.maximum(depth, 1e-6)) + cx
            v_px = -focal * (pts_cam[:, 1] / np.maximum(depth, 1e-6)) + cy

        if not np.any(valid_z):
            continue

        view_dir = -pts_cam / np.maximum(np.linalg.norm(pts_cam, axis=1, keepdims=True), 1e-8)
        cos_theta = np.sum(nrm_cam * view_dir, axis=1)

        in_bounds = (
            valid_z
            & (u_px >= 2.0)
            & (u_px <= iw - 3.0)
            & (v_px >= 2.0)
            & (v_px <= ih - 3.0)
            & (cos_theta > 0.35)
            & face_mask_local[body_local]
        )
        if not np.any(in_bounds):
            continue

        # Screen-space Z-buffer occlusion check on coarse 2px grid to reject back-facing overlaps.
        ui = np.rint(u_px[in_bounds] * 0.5).astype(int)
        vi_px = np.rint(v_px[in_bounds] * 0.5).astype(int)
        d_in = depth[in_bounds]
        zbuf = np.full((ih // 2 + 2, iw // 2 + 2), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (vi_px, ui), d_in)
        vis = d_in <= (zbuf[vi_px, ui] + 0.015)

        idx_vis = np.flatnonzero(in_bounds)[vis]
        if len(idx_vis) == 0:
            continue

        ux = u_px[idx_vis]
        vy = v_px[idx_vis]
        x0 = np.floor(ux).astype(int)
        y0 = np.floor(vy).astype(int)
        fx = (ux - x0)[:, None]
        fy = (vy - y0)[:, None]
        c00 = lin_rgb[y0, x0]
        c10 = lin_rgb[y0, x0 + 1]
        c01 = lin_rgb[y0 + 1, x0]
        c11 = lin_rgb[y0 + 1, x0 + 1]
        sampled = (1 - fx) * (1 - fy) * c00 + fx * (1 - fy) * c10 + (1 - fx) * fy * c01 + fx * fy * c11

        w = cos_theta[idx_vis] ** 3
        bl = body_local[idx_vis]
        np.add.at(accum_rgb, bl, sampled * w[:, None])
        np.add.at(accum_w, bl, w)

    has_photo = accum_w > 1e-4
    vertex_lin_rgb = np.zeros((len(body_part.vertices), 3), dtype=np.float64)
    vertex_conf = np.zeros((len(body_part.vertices),), dtype=np.float64)

    # Estimate canonical skin tone from clean cheek/forehead samples for seamless body fill.
    cheek_f = (
        (adapter.vertex_groups["left_cheek_region"][body_part.vertex_indices] > 0.5)
        | (adapter.vertex_groups["right_cheek_region"][body_part.vertex_indices] > 0.5)
        | (adapter.vertex_groups["forehead_region"][body_part.vertex_indices] > 0.5)
    ) & has_photo

    if np.any(has_photo):
        vertex_lin_rgb[has_photo] = accum_rgb[has_photo] / accum_w[has_photo, None]
        vertex_conf[has_photo] = np.clip(accum_w[has_photo] / (accum_w[has_photo] + 0.15), 0.0, 1.0)

        # Low-frequency harmonic delighting on projected face vertices: fit [1, nx, ny, nz]
        # to luminance and divide out directional lighting bias while preserving skin chroma.
        lum = (
            0.2126 * vertex_lin_rgb[has_photo, 0]
            + 0.7152 * vertex_lin_rgb[has_photo, 1]
            + 0.0722 * vertex_lin_rgb[has_photo, 2]
        )
        n_sub = body_normals[has_photo]
        design = np.column_stack([np.ones(len(n_sub)), n_sub[:, 0], n_sub[:, 1], n_sub[:, 2]])
        coeffs, *_ = np.linalg.lstsq(design, lum, rcond=None)
        pred_illum = np.clip(design @ coeffs, 0.25 * coeffs[0], 2.5 * coeffs[0])
        gain = np.clip(coeffs[0] / np.maximum(pred_illum, 1e-4), 0.68, 1.45)
        vertex_lin_rgb[has_photo] = np.clip(vertex_lin_rgb[has_photo] * gain[:, None], 0.0, 1.0)

    base_skin_lin = (
        np.median(vertex_lin_rgb[cheek_f], axis=0)
        if np.any(cheek_f)
        else np.array([0.46, 0.29, 0.22], dtype=np.float64)
    )

    # Seamless anatomical fill for uncovered vertices (neck, ears, cranium, torso, limbs)
    # with subtle physiological warmth on lips/cheeks/ears and deep oral cavity in mouth_sock.
    fill_lin = np.broadcast_to(base_skin_lin, (len(body_part.vertices), 3)).copy()
    lip_w = np.clip(
        adapter.vertex_groups["upper_lip"][body_part.vertex_indices]
        + adapter.vertex_groups["lower_lip"][body_part.vertex_indices],
        0.0,
        1.0,
    )
    ear_w = adapter.vertex_groups["ears"][body_part.vertex_indices]
    mouth_sock_w = adapter.vertex_groups["mouth_sock"][body_part.vertex_indices]

    # Subtle natural lip vermilion & rosy ear flush blended relative to subject's skin tone.
    lip_tint = base_skin_lin * np.array([0.92, 0.56, 0.52])
    fill_lin = fill_lin * (1.0 - 0.55 * lip_w[:, None]) + lip_tint[None, :] * (0.55 * lip_w[:, None])
    ear_tint = base_skin_lin * np.array([1.05, 0.88, 0.86])
    fill_lin = fill_lin * (1.0 - 0.25 * ear_w[:, None]) + ear_tint[None, :] * (0.25 * ear_w[:, None])

    blended_lin = vertex_conf[:, None] * vertex_lin_rgb + (1.0 - vertex_conf[:, None]) * fill_lin
    # Darken interior mouth sock unconditionally so open-mouth renders have rich oral depth.
    oral_dark = np.array([0.055, 0.015, 0.014], dtype=np.float64)
    blended_lin = blended_lin * (1.0 - 0.92 * mouth_sock_w[:, None]) + oral_dark[None, :] * (0.92 * mouth_sock_w[:, None])

    # Rasterize blended linear albedo + confidence into UV atlas.
    uv_lin, cov = _rasterize_part_attribute_uv(body_part, blended_lin, size=size)
    uv_lin = _dilate_uv_gutter(uv_lin, cov, max_dist=16)

    # Smooth boundary transition slightly only where photo confidence drops off, preserving crisp detail.
    uv_conf, _ = _rasterize_part_attribute_uv(body_part, vertex_conf, size=size)
    uv_conf = gaussian_filter(uv_conf, sigma=3.0)
    uv_smooth = np.stack([gaussian_filter(uv_lin[:, :, c], sigma=2.5) for c in range(3)], axis=-1)
    edge_zone = 4.0 * uv_conf * (1.0 - uv_conf)
    uv_final_lin = uv_lin * (1.0 - 0.45 * edge_zone[:, :, None]) + uv_smooth * (0.45 * edge_zone[:, :, None])

    # Convert back to sRGB uint8
    uv_final_lin = np.clip(uv_final_lin, 0.0, 1.0)
    uv_srgb = np.where(
        uv_final_lin <= 0.0031308,
        uv_final_lin * 12.92,
        1.055 * (uv_final_lin ** (1.0 / 2.4)) - 0.055,
    )
    albedo_u8 = np.clip(np.rint(uv_srgb * 255.0), 0, 255).astype(np.uint8)
    return albedo_u8, cov


def generate_gnm_regional_skin_maps(
    adapter: GNMBodyAdapter,
    body_part: GNMPartMesh,
    *,
    size: int = 2048,
    seed: int = 101,
) -> dict[str, np.ndarray]:
    """Generate physical-mm micro-skin normal, roughness, and cavity maps modulated by GNM regions."""
    rng = np.random.default_rng(seed)
    # Build high-frequency tileable dermal ridge + pore height field (tiled cleanly across UV).
    tile = 512
    n_broad = _periodic_value_noise(tile, 20, rng)
    n_mid = _periodic_value_noise(tile, 64, rng)
    n_fine = _periodic_value_noise(tile, 160, rng)
    tile_h = 0.42 * n_broad + 0.36 * n_mid + 0.22 * n_fine

    yy, xx = np.mgrid[0:tile, 0:tile].astype(np.float64)
    pores = np.zeros((tile, tile), dtype=np.float64)
    n_pores = 480
    px = rng.uniform(0, tile, n_pores)
    py = rng.uniform(0, tile, n_pores)
    pr = rng.uniform(tile / 240.0, tile / 130.0, n_pores)
    pd = rng.uniform(0.16, 0.36, n_pores)
    for cx, cy, rad, dep in zip(px, py, pr, pd):
        dx = np.minimum(np.abs(xx - cx), tile - np.abs(xx - cx))
        dy = np.minimum(np.abs(yy - cy), tile - np.abs(yy - cy))
        d2 = (dx * dx + dy * dy) / (rad * rad)
        m = d2 < 9.0
        if np.any(m):
            pores[m] -= dep * np.exp(-0.5 * d2[m])

    tile_relief = tile_h + 0.45 * pores
    tile_relief = (tile_relief - tile_relief.min()) / max(1e-8, tile_relief.max() - tile_relief.min())
    reps = max(1, size // tile)
    relief = np.tile(tile_relief, (reps, reps))[:size, :size]

    # Rasterize regional skin properties from GNM's 53 anatomical vertex groups.
    vi = body_part.vertex_indices
    tzone_v = np.clip(
        adapter.vertex_groups["nose_region"][vi]
        + adapter.vertex_groups["forehead_region"][vi]
        + 0.7 * adapter.vertex_groups["chin_region"][vi],
        0.0,
        1.0,
    )
    cheek_v = np.clip(
        adapter.vertex_groups["left_cheek_region"][vi]
        + adapter.vertex_groups["right_cheek_region"][vi]
        + adapter.vertex_groups["left_zygomatic_region"][vi]
        + adapter.vertex_groups["right_zygomatic_region"][vi],
        0.0,
        1.0,
    )
    lip_v = np.clip(
        adapter.vertex_groups["upper_lip"][vi] + adapter.vertex_groups["lower_lip"][vi],
        0.0,
        1.0,
    )
    orbital_v = np.clip(
        adapter.vertex_groups["left_orbital_region"][vi]
        + adapter.vertex_groups["right_orbital_region"][vi],
        0.0,
        1.0,
    )
    mouth_sock_v = adapter.vertex_groups["mouth_sock"][vi]

    # Stack 5 regional weights and rasterize in one pass!
    reg_stack = np.column_stack([tzone_v, cheek_v, lip_v, orbital_v, mouth_sock_v])
    reg_uv, cov = _rasterize_part_attribute_uv(body_part, reg_stack, size=size)
    reg_uv = _dilate_uv_gutter(reg_uv, cov, max_dist=12)
    tzone_uv = gaussian_filter(reg_uv[:, :, 0], sigma=2.5)
    cheek_uv = gaussian_filter(reg_uv[:, :, 1], sigma=2.5)
    lip_uv = gaussian_filter(reg_uv[:, :, 2], sigma=1.5)
    orbital_uv = gaussian_filter(reg_uv[:, :, 3], sigma=2.0)
    msock_uv = gaussian_filter(reg_uv[:, :, 4], sigma=1.5)

    # Vertical fine lip creases blended over lip_uv (instead of circular skin pores).
    lip_ridge_x = np.linspace(0.0, 260.0 * np.pi, size)
    lip_creases = 0.5 + 0.5 * np.sin(lip_ridge_x[None, :] + 3.0 * relief)
    eff_relief = relief * (1.0 - 0.75 * lip_uv) + lip_creases * (0.75 * lip_uv)

    # Regional normal amplitude: strongest on nose/cheeks/lips, softer on body dermis & eyelids.
    amp = 2.0 + 1.8 * tzone_uv + 1.2 * cheek_uv + 2.2 * lip_uv - 0.5 * orbital_uv
    amp = np.clip(amp * (1.0 - msock_uv), 0.2, 4.5)

    gx = 0.5 * (np.roll(eff_relief, -1, axis=1) - np.roll(eff_relief, 1, axis=1))
    gy = 0.5 * (np.roll(eff_relief, -1, axis=0) - np.roll(eff_relief, 1, axis=0))
    nx = -gx * amp
    ny = gy * amp  # OpenGL +Y-up tangent normal
    nz = np.ones_like(nx)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    normal_u8 = np.stack(
        [
            np.clip((nx * inv_l * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((ny * inv_l * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((nz * inv_l * 0.5 + 0.5) * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    # Calibrated non-waxy roughness: body dermis ~0.55, cheeks ~0.50, T-zone ~0.44, lips ~0.38, mouth_sock ~0.78.
    rough_base = (
        0.55
        - 0.11 * tzone_uv
        - 0.05 * cheek_uv
        - 0.17 * lip_uv
        - 0.06 * orbital_uv
        + 0.23 * msock_uv
    )
    rough = np.clip(rough_base + 0.05 * (0.5 - eff_relief), 0.30, 0.85)
    rough_u8 = np.clip(np.rint(rough * 255.0), 0, 255).astype(np.uint8)
    cavity_u8 = np.clip(np.rint((0.82 + 0.18 * eff_relief) * 255.0), 0, 255).astype(np.uint8)

    return {
        "normal": normal_u8,
        "roughness": rough_u8,
        "cavity": cavity_u8,
    }


def generate_gnm_eye_texture(
    *,
    size: int = 1024,
    iris_rgb_outer: tuple[float, float, float] = (0.14, 0.09, 0.06),
    iris_rgb_inner: tuple[float, float, float] = (0.34, 0.22, 0.12),
    seed: int = 77,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate optical iris/limbus/sclera albedo + roughness aligned strictly to GNM eye UV `(0.5, 0.5)`.

    Verified GNM EyeLeft/EyeRight UV radii:
      pupil radius  = 0.050
      iris radius   = 0.185
      sclera radius = 0.461
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    u = xx / (size - 1)
    v = 1.0 - yy / (size - 1)
    du = u - 0.5
    dv = v - 0.5
    r = np.hypot(du, dv)
    theta = np.arctan2(dv, du)

    r_pupil = 0.052
    r_iris = 0.185
    r_limbus_outer = 0.205

    # Warm off-white sclera with delicate peripheral capillary blush (never pure 1.0 white!).
    sclera = np.empty((size, size, 3), dtype=np.float64)
    sclera[:, :, 0] = 0.86 - 0.08 * np.clip((r - r_limbus_outer) / 0.26, 0.0, 1.0)
    sclera[:, :, 1] = 0.82 - 0.14 * np.clip((r - r_limbus_outer) / 0.26, 0.0, 1.0)
    sclera[:, :, 2] = 0.78 - 0.15 * np.clip((r - r_limbus_outer) / 0.26, 0.0, 1.0)

    # Radial iris fibers + collarette crypt structure.
    angles = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    fiber_profile = rng.normal(0.0, 1.0, size=len(angles))
    fiber_profile = gaussian_filter(fiber_profile, sigma=1.4, mode="wrap")
    fiber_val = np.interp(theta, angles, fiber_profile)
    fine_noise = _periodic_value_noise(size, 64, rng) - 0.5

    t_iris = np.clip((r - r_pupil) / max(1e-6, r_iris - r_pupil), 0.0, 1.0)
    c_in = np.asarray(iris_rgb_inner, dtype=np.float64)
    c_out = np.asarray(iris_rgb_outer, dtype=np.float64)
    collarette = np.exp(-0.5 * ((t_iris - 0.34) / 0.11) ** 2)
    iris_col = (
        c_in[None, None, :] * (1.0 - t_iris[:, :, None])
        + c_out[None, None, :] * t_iris[:, :, None]
        + (0.07 * fiber_val + 0.05 * collarette + 0.04 * fine_noise)[:, :, None]
    )
    # Dark anatomical limbal ring at iris/sclera boundary.
    limbus = np.exp(-0.5 * ((r - r_iris) / 0.014) ** 2)
    iris_col *= (1.0 - 0.55 * limbus[:, :, None])
    iris_col = np.clip(iris_col, 0.02, 0.95)

    # Smooth transitions: pupil -> iris -> limbus -> sclera.
    w_iris = np.clip((r_limbus_outer - r) / (r_limbus_outer - r_iris + 1e-6), 0.0, 1.0)
    col = sclera * (1.0 - w_iris[:, :, None]) + iris_col * w_iris[:, :, None]
    w_pupil = np.clip((r_pupil + 0.006 - r) / 0.010, 0.0, 1.0)
    col = col * (1.0 - w_pupil[:, :, None]) + np.array([0.012, 0.012, 0.014])[None, None, :] * w_pupil[:, :, None]

    albedo_u8 = np.clip(np.rint(col * 255.0), 0, 255).astype(np.uint8)
    # Wet ocular surface roughness: 0.05 over iris/pupil, 0.10 on moist sclera.
    rough = 0.10 - 0.05 * w_iris
    rough_u8 = np.clip(np.rint(rough * 255.0), 0, 255).astype(np.uint8)
    return albedo_u8, rough_u8


def generate_gnm_oral_textures(
    adapter: GNMBodyAdapter,
    upper_part: GNMPartMesh,
    lower_part: GNMPartMesh,
    tongue_part: GNMPartMesh,
    *,
    size: int = 1024,
    seed: int = 55,
) -> dict[str, np.ndarray]:
    """Generate vertex-group-exact teeth/gums and papillae tongue textures."""
    rng = np.random.default_rng(seed)
    grain = _periodic_value_noise(size, 64, rng)

    # Combine upper + lower teeth/gums masks into shared TEETH_AND_GUMS [0,1]^2 UV space.
    u_teeth, u_cov = _rasterize_part_attribute_uv(
        upper_part, adapter.vertex_groups["teeth"][upper_part.vertex_indices], size=size
    )
    l_teeth, l_cov = _rasterize_part_attribute_uv(
        lower_part, adapter.vertex_groups["teeth"][lower_part.vertex_indices], size=size
    )
    cov = u_cov | l_cov
    teeth_mask = np.where(u_cov, u_teeth, l_teeth)
    teeth_mask = _dilate_uv_gutter(teeth_mask, cov, max_dist=12)
    teeth_mask = np.clip(gaussian_filter(teeth_mask, sigma=1.2), 0.0, 1.0)

    # Realistic warm ivory enamel + natural pink-coral gingival tissue.
    enamel = np.stack(
        [0.84 - 0.04 * grain, 0.80 - 0.05 * grain, 0.72 - 0.06 * grain], axis=-1
    )
    gums = np.stack(
        [0.58 + 0.06 * grain, 0.25 + 0.04 * grain, 0.26 + 0.04 * grain], axis=-1
    )
    oral_rgb = enamel * teeth_mask[:, :, None] + gums * (1.0 - teeth_mask[:, :, None])
    oral_rough = 0.17 * teeth_mask + 0.28 * (1.0 - teeth_mask)

    # Tongue albedo + fine papillae roughness.
    p_fine = _periodic_value_noise(size, 140, rng)
    tongue_rgb = np.stack(
        [0.54 + 0.07 * p_fine, 0.24 + 0.05 * p_fine, 0.26 + 0.05 * p_fine], axis=-1
    )
    tongue_rough = 0.30 + 0.08 * p_fine

    return {
        "teeth_gums_albedo": np.clip(np.rint(oral_rgb * 255.0), 0, 255).astype(np.uint8),
        "teeth_gums_roughness": np.clip(np.rint(oral_rough * 255.0), 0, 255).astype(np.uint8),
        "tongue_albedo": np.clip(np.rint(tongue_rgb * 255.0), 0, 255).astype(np.uint8),
        "tongue_roughness": np.clip(np.rint(tongue_rough * 255.0), 0, 255).astype(np.uint8),
    }


def build_gnm_appearance_pack(
    character_id: str,
    *,
    fit_npz_path: Path,
    image_paths: list[Path],
    out_dir: Path,
    skin_size: int = 2048,
    eye_size: int = 1024,
    oral_size: int = 1024,
    iris_rgb_outer: tuple[float, float, float] = (0.14, 0.09, 0.06),
    iris_rgb_inner: tuple[float, float, float] = (0.34, 0.22, 0.12),
) -> dict[str, Any]:
    """Generate and save a complete power-of-two GNM Body v4 PBR texture suite + manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fit = np.load(Path(fit_npz_path), allow_pickle=True)
    body_id = np.asarray(fit["body_identity"], dtype=np.float64)
    head_id = np.asarray(fit["head_identity"], dtype=np.float64)
    head_rot = np.asarray(fit["head_rotations"], dtype=np.float64)
    head_trans = np.asarray(fit["head_translations"], dtype=np.float64)

    adapter = GNMBodyAdapter()
    parts = adapter.split_parts(identity=body_id)

    skin_albedo, _ = project_multiview_delit_albedo(
        adapter,
        parts["Body"],
        image_paths=image_paths,
        head_rotations=head_rot,
        head_translations=head_trans,
        head_identity=head_id,
        body_identity=body_id,
        projected_uv_px=np.asarray(fit["projected_uv_px"], dtype=np.float64) if "projected_uv_px" in fit else None,
        posed_cam_vertices=np.asarray(fit["posed_cam_vertices"], dtype=np.float64) if "posed_cam_vertices" in fit else None,
        fit_image_wh=tuple(int(x) for x in fit["fit_image_wh"]) if "fit_image_wh" in fit else None,
        size=skin_size,
    )
    skin_micro = generate_gnm_regional_skin_maps(adapter, parts["Body"], size=skin_size)
    eye_albedo, eye_rough = generate_gnm_eye_texture(
        size=eye_size, iris_rgb_outer=iris_rgb_outer, iris_rgb_inner=iris_rgb_inner
    )
    oral = generate_gnm_oral_textures(
        adapter,
        parts["UpperTeethGums"],
        parts["LowerTeethGums"],
        parts["Tongue"],
        size=oral_size,
    )

    files: dict[str, np.ndarray] = {
        "skin_albedo.png": skin_albedo,
        "skin_normal.png": skin_micro["normal"],
        "skin_roughness.png": skin_micro["roughness"],
        "skin_cavity.png": skin_micro["cavity"],
        "eye_albedo.png": eye_albedo,
        "eye_roughness.png": eye_rough,
        "teeth_gums_albedo.png": oral["teeth_gums_albedo"],
        "teeth_gums_roughness.png": oral["teeth_gums_roughness"],
        "tongue_albedo.png": oral["tongue_albedo"],
        "tongue_roughness.png": oral["tongue_roughness"],
    }
    receipts: dict[str, dict[str, Any]] = {}
    for fname, arr in files.items():
        p = out / fname
        Image.fromarray(arr).save(p)
        receipts[fname] = {
            "path": str(p.relative_to(out)),
            "shape": list(arr.shape),
            "sha256": sha256_file(p),
        }

    manifest = {
        "character_id": character_id,
        "foundation": "GNM Body v4",
        "skin_resolution": skin_size,
        "eye_resolution": eye_size,
        "oral_resolution": oral_size,
        "textures": receipts,
    }
    atomic_write_json(out / "appearance_manifest.json", manifest)
    return manifest
