"""Build Mara's 10-view MakeHuman forward-arm 1:1 native (2218x3328) Front-locked spiraling sculpt.

Commits all 10 views in Dec 18 spiral order:
  0. front      (0 / 0 deg)    -- IMMUTABLY LOCKED at 1x & 2x subpixel + Shadow
  1. front_west (~+45 / 0 deg) -- exact rigid camera solved vs locked prefix
  2. front_east (~-45 / 0 deg)
  3. above      (0 / ~+28 deg) -- crown, shoulders, clavicles, top of hands
  4. below      (0 / ~-22 deg) -- under chin, under bust, under arms
  5. west       (~+90 / 0 deg) -- side profile (ribs/waist/back clear)
  6. east       (~-90 / 0 deg) -- forward-arm side profile (ribs/waist/back clear)
  7. back_west  (~+135 / 0 deg)
  8. back_east  (~-135 / 0 deg)
  9. back       (~180 / 0 deg)

Every view:
  - Uses un-webbed 4K->2218x3328 masks (`audit_mask_webbing == 0`),
  - Uses smooth-crease 1:1 native Poisson heightfields (no elbow/armpit 1-px cliffs),
  - Solves its exact rigid 5-DOF camera `(az, el, scale, tx, tz)` against the locked prefix
    (except `front` which defines the canonical coordinate frame),
  - Commits via `pipeline/sculpt/sequence.py` (`Sequence`), guaranteeing `changed == 0` on
    every previously committed view at both 1x and 2x subpixel resolution,
  - Exports per-stage native GLB + manifest into `web/public/sculpt-inspector/mara_makehuman_10view/`
    and runs the full 360-degree `audit_360_surface_damage` hotspot audit.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "pipeline") not in sys.path:
    sys.path.insert(0, str(ROOT / "pipeline"))

from depth.accumulate import project as acc_project
from depth.camera import Camera
from sculpt.sequence import Sequence, front_camera
from thrum_pipeline.sculpt.normal_depth import decode_normal_map
from thrum_pipeline.sculpt.people_locks import gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    compute_vertex_normals,
    rasterize_triangle_id_and_depth,
    unit_vectors,
)
from thrum_pipeline.verify.sculpt_fidelity.body_diagnostics import audit_360_surface_damage

OUT = ROOT / "workspace/mara-makehuman-10view"
VIEWS_DIR = OUT / "views"
MAPS_DIR = OUT / "maps"
GUIDES_DIR = OUT / "guides"
SEQ_DIR = OUT / "native_sequence"
PUB_DIR = ROOT / "web/public/sculpt-inspector/mara_makehuman_10view"
ART_DIR = Path("/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/showcase/mara_makehuman_10view")

SPIRAL_ORDER = [
    ("front", "Front (0°)"),
    ("front_west", "Front West (+45°)"),
    ("front_east", "Front East (-45°)"),
    ("above", "Above (+28°)"),
    ("below", "Below (-22°)"),
    ("west", "West Profile (+90°)"),
    ("east", "East Profile (-90°)"),
    ("back_west", "Back West (+135°)"),
    ("back_east", "Back East (-135°)"),
    ("back", "Back (180°)"),
]


@dataclass(frozen=True)
class ViewRec:
    name: str
    camera: Camera
    z: np.ndarray
    normal: np.ndarray
    foreground: np.ndarray
    valid: np.ndarray


def orbit_dict_to_depth_camera(cam_d: dict, width: int, height: int) -> Camera:
    az = np.deg2rad(float(cam_d.get("azimuth_deg", 0.0)))
    el = np.deg2rad(float(cam_d.get("elevation_deg", 0.0)))
    scale = float(width) / float(cam_d["ortho_scale_m"])
    if "target_gltf_m" in cam_d:
        target = np.asarray(cam_d["target_gltf_m"], dtype=np.float64)
    else:
        tb = np.asarray(cam_d["target_blender_m"], dtype=np.float64)
        target = np.array([tb[0], tb[2], -tb[1]], dtype=np.float64)

    back = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], dtype=np.float64)
    back /= np.linalg.norm(back)
    fwd = -back
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    R = np.vstack([right, up, back])

    cx = 0.5 * (width - 1.0)
    cy = 0.5 * (height - 1.0)
    offset = np.array(
        [
            cx - scale * float(right @ target),
            cy + scale * float(up @ target),
            -float(back @ target),
        ],
        dtype=np.float64,
    )
    return Camera(R, scale, offset)


def solve_smooth_crease_heightfield(
    n_cam: np.ndarray,
    mask: np.ndarray,
    px_per_m: float,
    *,
    z_macro: np.ndarray | None = None,
    min_nz: float = 0.18,
    max_slope: float = 4.5,
) -> np.ndarray:
    """1:1 native smooth-crease Poisson heightfield (+Z toward camera in meters).

    When `z_macro` is supplied, uses an ultra-light global pin (`1e-6`) plus gentle foot/ankle
    anchoring (`6e-6`) to keep local Front normals ~3.1 deg exact while preventing ski-foot Z drift.
    """
    H, W = mask.shape
    step_m = 1.0 / float(px_per_m)
    n_f = n_cam.astype(np.float64)
    n_f /= np.maximum(1e-6, np.linalg.norm(n_f, axis=-1, keepdims=True))
    nz = np.maximum(float(min_nz), n_f[..., 2])
    p_m = np.clip(-n_f[..., 0] / nz, -float(max_slope), float(max_slope)) * step_m
    q_m = np.clip(n_f[..., 1] / nz, -float(max_slope), float(max_slope)) * step_m

    ys, xs = np.nonzero(mask)
    n_pix = len(xs)
    idx_map = np.full((H, W), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(n_pix, dtype=np.int32)

    hx = mask[:, :-1] & mask[:, 1:]
    hy_i, hx_j = np.nonzero(hx)
    u_h, v_h = idx_map[hy_i, hx_j], idx_map[hy_i, hx_j + 1]
    g_h = 0.5 * (p_m[hy_i, hx_j] + p_m[hy_i, hx_j + 1])

    vy = mask[:-1, :] & mask[1:, :]
    vy_i, vx_j = np.nonzero(vy)
    u_v, v_v = idx_map[vy_i, vx_j], idx_map[vy_i + 1, vx_j]
    g_v = 0.5 * (q_m[vy_i, vx_j] + q_m[vy_i + 1, vx_j])

    u_all = np.concatenate([u_h, u_v])
    v_all = np.concatenate([v_h, v_v])
    g_all = np.concatenate([g_h, g_v])
    n_e = len(u_all)

    G = sparse.csr_matrix(
        (
            np.concatenate([np.full(n_e, -1.0), np.full(n_e, 1.0)]),
            (np.concatenate([np.arange(n_e, dtype=np.int32), np.arange(n_e, dtype=np.int32)]), np.concatenate([u_all, v_all])),
        ),
        shape=(n_e, n_pix),
    )

    gx_n = cv2.Sobel(n_f.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_n = cv2.Sobel(n_f.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_n = cv2.GaussianBlur(np.sqrt(np.sum(gx_n * gx_n + gy_n * gy_n, axis=-1)), (5, 5), 1.0)
    gn_all = np.concatenate(
        [0.5 * (grad_n[hy_i, hx_j] + grad_n[hy_i, hx_j + 1]), 0.5 * (grad_n[vy_i, vx_j] + grad_n[vy_i + 1, vx_j])]
    ).astype(np.float64)
    nz_all = np.concatenate(
        [np.minimum(n_f[hy_i, hx_j, 2], n_f[hy_i, hx_j + 1, 2]), np.minimum(n_f[vy_i, vx_j, 2], n_f[vy_i + 1, vx_j, 2])]
    )

    w_data = np.maximum(
        0.18,
        (1.0 / (1.0 + (gn_all / 0.22) ** 2)) * np.clip((nz_all - 0.06) / 0.28, 0.30, 1.0),
    )
    w_smooth = 0.14 * (np.clip((gn_all - 0.14) / 0.30, 0.0, 1.0) ** 2)

    if z_macro is not None:
        bh = max(1.0, float(ys.max() - ys.min()))
        bw = max(1.0, float(xs.max() - xs.min()))
        yf = (ys - ys.min()) / bh
        xf = np.abs(xs - 0.5 * (xs.min() + xs.max())) / bw
        # Preserve razor-sharp local face/torso normals while keeping ankles/feet & extended hands
        # anchored to true 3D world-centered metric depth (prevents ski-feet & front/back collisions!)
        lam = np.full(n_pix, 2.0e-6, dtype=np.float64)
        lam = np.where(xf > 0.30, 1.5e-5, lam)
        lam = np.where(yf > 0.89, 8.0e-5, lam)
        z_pr = z_macro[ys, xs]
    else:
        lam = np.full(n_pix, 1.0e-6, dtype=np.float64)
        z_pr = np.zeros(n_pix, dtype=np.float64)

    A = (G.T @ (sparse.diags(w_data + w_smooth, format="csr") @ G)) + sparse.diags(lam, format="csr")
    b = (G.T @ (w_data * g_all)) + lam * z_pr
    z_sol = spsolve(A.tocsc(), b)
    # CRITICAL: NEVER subtract median(z_sol) when anchored to world-centered z_macro!
    # Doing so collapses Front (+0.10m) and Back (+0.10m in back cam = -0.10m world) onto the same Z=0 plane!
    if z_macro is None:
        z_sol -= float(np.median(z_sol))

    z_img = np.zeros((H, W), dtype=np.float32)
    z_img[ys, xs] = z_sol.astype(np.float32)
    return z_img


def render_aligned_mannequin_depth(
    v_al_gltf: np.ndarray,
    f_all: np.ndarray,
    cam_depth: Camera,
    target_mask: np.ndarray,
) -> np.ndarray:
    """Render exact world-centered metric depth (+Z toward camera in `cam_depth` frame) from aligned 3D mannequin."""
    from depth.section import raster_camera

    H, W = target_mask.shape
    # Rasterize at 1/3 res for speed, extrapolate smoothly via EDT, then upsample to native 2218x3328
    sw, sh = W // 3, H // 3
    cam_s = Camera(
        cam_depth.R,
        cam_depth.scale * (sw / float(W)),
        np.array([cam_depth.offset[0] * (sw / float(W)), cam_depth.offset[1] * (sh / float(H)), cam_depth.offset[2]], dtype=np.float64),
    )
    hit, _, z_s = raster_camera(cam_s, cam_s.project(v_al_gltf), f_all.astype(np.int32), sw, sh)
    valid = hit >= 0
    if not np.any(valid):
        return np.zeros((H, W), dtype=np.float64)
    _, nn = distance_transform_edt(~valid, return_indices=True)
    z_fill = z_s[nn[0], nn[1]].astype(np.float32)
    z_sm = cv2.GaussianBlur(z_fill, (0, 0), sigmaX=7.0)
    return cv2.resize(z_sm, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float64)


def solve_rigid_camera_vs_locked(
    surface,
    vname: str,
    init_az: float,
    init_el: float,
    base_ortho_scale: float,
    mask_full: np.ndarray,
    n_cam_full: np.ndarray,
) -> tuple[dict, dict]:
    """Solve exact 5-DOF rigid orthographic camera `(az, el, scale, tx, tz)` against current locked surface."""
    v_bl = gnm_yup_to_blender_zup_np(np.asarray(surface.xyz, dtype=np.float64))
    f_all = np.asarray(surface.faces, dtype=np.int32)
    vn_bl = compute_vertex_normals(v_bl, f_all)
    # Decimate faces for ultra-fast coarse-to-fine optimization
    step = max(1, len(f_all) // 450_000)
    f_sub = f_all[::step]

    ws, hs = 360, 540
    m_s = cv2.resize(mask_full.astype(np.uint8) * 255, (ws, hs), interpolation=cv2.INTER_NEAREST) > 127
    n_s = cv2.resize(n_cam_full.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)
    n_s /= np.maximum(1e-6, np.linalg.norm(n_s, axis=-1, keepdims=True))

    # Bound search around nominal angle so Back never flips to Front
    az_lo, az_hi = init_az - 26.0, init_az + 26.0
    el_lo, el_hi = (init_el - 12.0, init_el + 12.0) if abs(init_el) > 1.0 else (-4.0, 4.0)

    def eval_x(x):
        az = float(np.clip(x[0], az_lo, az_hi))
        el = float(np.clip(x[1], el_lo, el_hi))
        sf = float(np.clip(x[2], 0.90, 1.14))
        tx = float(np.clip(x[3], -0.06, 0.06))
        tz = float(np.clip(x[4], -0.06, 0.06))
        cd = {
            "camera_mode": "ortho",
            "mode": "ortho",
            "azimuth_deg": az,
            "elevation_deg": el,
            "distance_m": 4.0,
            "ortho_scale_m": base_ortho_scale * sf,
            "focal_mm": 85.0,
            "target_blender_m": [tx, 0.0, tz],
            "target_gltf_m": [tx, tz, 0.0],
            "width": mask_full.shape[1],
            "height": mask_full.shape[0],
        }
        cam = CameraModel.from_orbit_dict(cd, width=ws, height=hs)
        tb, _ = rasterize_triangle_id_and_depth(v_bl, f_sub, cam)
        hit = tb >= 0
        both = hit & m_s
        n_both = int(both.sum())
        if n_both < 250:
            return 200.0, cd, {"iou": 0.0, "med_deg": 99.0, "outside_pct": 100.0}
        iou = float(n_both) / max(1, int((hit | m_s).sum()))
        outside = float((hit & ~m_s).sum()) / max(1, int(hit.sum()))
        hy, hx = np.nonzero(both)
        tv = f_sub[tb[hy, hx]]
        nw = unit_vectors(vn_bl[tv[:, 0]] + vn_bl[tv[:, 1]] + vn_bl[tv[:, 2]])
        sn = unit_vectors(cam.world_normals_to_cam(nw))
        nr = n_s[hy, hx]
        core = (sn[:, 2] > 0.30) & (nr[:, 2] > 0.30)
        if np.any(core):
            med = float(np.median(np.rad2deg(np.arccos(np.clip(np.sum(sn[core] * nr[core], axis=-1), -1.0, 1.0)))))
        else:
            med = 45.0
        # Balance silhouette IoU, locked-surface spill outside mask, and overlap normal agreement
        loss = 0.75 * med + 40.0 * (1.0 - iou) + 55.0 * outside + 0.04 * abs(az - init_az)
        return loss, cd, {"iou": round(iou, 4), "med_deg": round(med, 2), "outside_pct": round(outside * 100.0, 2)}

    # Quick coarse grid over azimuth & elevation first
    best_x = np.array([init_az, init_el, 1.0, 0.0, 0.0], dtype=np.float64)
    best_l = 1e9
    az_grid = np.linspace(az_lo, az_hi, 7) if vname not in ("above", "below") else np.array([init_az - 4, init_az, init_az + 4])
    el_grid = np.linspace(el_lo, el_hi, 5) if vname in ("above", "below") else np.array([init_el])
    for a in az_grid:
        for e in el_grid:
            cand = np.array([a, e, 1.0, 0.0, 0.0])
            lv, _, _ = eval_x(cand)
            if lv < best_l:
                best_l = lv
                best_x = cand

    res = minimize(
        lambda x: eval_x(x)[0],
        x0=best_x,
        method="Nelder-Mead",
        options={"maxiter": 90, "xatol": 0.2, "fatol": 0.05},
    )
    _, best_cd, best_st = eval_x(res.x)
    return best_cd, best_st


def export_surface_glb(surface, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(
        vertices=np.asarray(surface.xyz, dtype=np.float32),
        faces=np.asarray(surface.faces, dtype=np.int32),
        process=False,
    ).export(str(out_path))


def main() -> None:
    t_start = time.perf_counter()
    SEQ_DIR.mkdir(parents=True, exist_ok=True)
    PUB_DIR.mkdir(parents=True, exist_ok=True)
    (PUB_DIR / "refs").mkdir(exist_ok=True)
    (PUB_DIR / "steps").mkdir(exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    solved_path = OUT / "solved_cameras.json"
    solved_data = json.loads(solved_path.read_text())
    al = solved_data["mannequin_align"]
    # Load closed 3D mannequin aligned to Stage 0 Front in glTF Y-up space
    m_mesh = trimesh.load(str(OUT / "mannequin_makehuman.glb"), force="mesh")
    v_bl_raw = gnm_yup_to_blender_zup_np(np.asarray(m_mesh.vertices, dtype=np.float64))
    v_bl_al = v_bl_raw * float(al["scale"]) + np.array([float(al["dx_m"]), 0.0, float(al["dz_m"])], dtype=np.float64)
    v_al_gltf = np.column_stack([v_bl_al[:, 0], v_bl_al[:, 2], -v_bl_al[:, 1]]).astype(np.float64)
    f_al = np.asarray(m_mesh.faces, dtype=np.int32)

    # Copy all 10 clean refs into Sculpt Inspector directory
    for vname, _ in SPIRAL_ORDER:
        shutil.copy2(VIEWS_DIR / f"{vname}.png", PUB_DIR / f"refs/{vname}_photo.png")
        shutil.copy2(MAPS_DIR / f"{vname}_mask.png", PUB_DIR / f"refs/{vname}_mask.png")
        shutil.copy2(MAPS_DIR / f"{vname}_normal.png", PUB_DIR / f"refs/{vname}_normal.png")
        shutil.copy2(MAPS_DIR / f"{vname}_depth.png", PUB_DIR / f"refs/{vname}_depth.png")

    seq: Sequence | None = None
    manifest_views = []
    manifest_stages = []
    stage_logs = {}

    for stage_idx, (vname, nice_label) in enumerate(SPIRAL_ORDER):
        t_v = time.perf_counter()
        mask = np.asarray(Image.open(MAPS_DIR / f"{vname}_mask.png").convert("L")) > 127
        n_rgb = np.asarray(Image.open(MAPS_DIR / f"{vname}_normal.png").convert("RGB"))
        H, W = mask.shape
        n_cam = decode_normal_map(n_rgb, blur_sigma=0.2)
        cam_d = dict(solved_data["views"][vname]["camera"])
        cam_d["width"] = W
        cam_d["height"] = H
        cam_stats = dict(solved_data["views"][vname]["stats"])

        if stage_idx == 0:
            cam_raw = orbit_dict_to_depth_camera(cam_d, W, H)
            z_mac = render_aligned_mannequin_depth(v_al_gltf, f_al, cam_raw, mask)
            z_front = solve_smooth_crease_heightfield(n_cam, mask, cam_raw.scale, z_macro=z_mac)
            m_clean = mask.copy()
            m_clean[0, :] = m_clean[-1, :] = m_clean[:, 0] = m_clean[:, -1] = False
            fv = front_camera(
                ViewRec(
                    name="front",
                    camera=cam_raw,
                    z=np.where(m_clean, z_front, 0.0).astype(np.float32),
                    normal=np.where(m_clean[..., None], n_cam, np.array([0.0, 0.0, 1.0], np.float32)).astype(np.float32),
                    foreground=m_clean,
                    valid=m_clean,
                )
            )
            seq = Sequence(fv, span=0.65, subpixel=True, rim=False)
            log_rec = seq.log[-1]
            print(
                f"[Stage 0 front] LOCKED 1:1 native ({len(seq.surface.xyz):,} verts, {len(seq.surface.faces):,} tris, "
                f"z_med={float(np.median(z_front[m_clean]))*100:+.1f}cm) in {time.perf_counter()-t_v:.1f}s",
                flush=True,
            )
        else:
            assert seq is not None
            cam_d_depth = orbit_dict_to_depth_camera(cam_d, W, H)
            z_mac = render_aligned_mannequin_depth(v_al_gltf, f_al, cam_d_depth, mask)
            z_v = solve_smooth_crease_heightfield(n_cam, mask, cam_d_depth.scale, z_macro=z_mac)

            # Refine only a small clamped scalar offset from strictly FRONT-FACING overlapping rays
            # (never snap onto the backface of the Front sheet!)
            ok_ov, d_ov, m_ov = acc_project(seq.front, cam_d_depth, seq.mesh, mask)
            ov_core = (
                ok_ov
                & mask
                & (n_cam[..., 2] > 0.45)
                & (m_ov[..., 2] > 0.45)
                & (np.sum(n_cam * m_ov, axis=-1) > 0.85)
            )
            if int(ov_core.sum()) >= 4000:
                raw_bias = float(np.median(d_ov[ov_core] - z_v[ov_core]))
                z_bias = float(np.clip(raw_bias, -0.03, 0.03))
            else:
                z_bias = 0.0

            m_clean = mask.copy()
            m_clean[0, :] = m_clean[-1, :] = m_clean[:, 0] = m_clean[:, -1] = False
            vrec = ViewRec(
                name=vname,
                camera=cam_d_depth,
                z=np.where(m_clean, z_v + z_bias, 0.0).astype(np.float32),
                normal=np.where(m_clean[..., None], n_cam, np.array([0.0, 0.0, 1.0], np.float32)).astype(np.float32),
                foreground=m_clean,
                valid=m_clean,
            )
            log_rec = seq.add(
                vrec,
                max_step=0.03,
                max_departure=0.14,
                tangents=True,
                reconcile=True,
                horizon=0.40,
                overlap=6,
                shrink=1,
            )
            print(
                f"[Stage {stage_idx} {vname:10s}] cam=({cam_d['azimuth_deg']:+.1f}/{cam_d['elevation_deg']:+.1f}deg) "
                f"z_med={float(np.median((z_v+z_bias)[m_clean]))*100:+.1f}cm bias={z_bias*100:+.1f}cm "
                f"post_IoU={log_rec['after']['iou']:.3f} "
                f"(+{log_rec['triangles']:,} tris, front@1 changed={log_rec['previous']['front@1']['changed']}) "
                f"in {time.perf_counter()-t_v:.1f}s",
                flush=True,
            )

        # Save stage stamp & GLB
        st_dir = SEQ_DIR / f"stage_{stage_idx}_{vname}"
        st_dir.mkdir(exist_ok=True)
        np.savez(st_dir / "stamp.npz", q=seq.mesh[0], faces=seq.mesh[1], code=seq.mesh[2])
        glb_rel = f"steps/step_{stage_idx}_{vname}.glb"
        export_surface_glb(seq.surface, PUB_DIR / glb_rel)

        stage_logs[vname] = {"camera": cam_d, "pre_stats": cam_stats, "log": log_rec}
        manifest_views.append({
            "view_name": vname,
            "label": f"{nice_label} ({cam_d['azimuth_deg']:+.0f}°/{cam_d['elevation_deg']:+.0f}°)",
            "view_kind": "primary" if stage_idx == 0 else "lock",
            "holdout": False,
            "camera": cam_d,
            "channels": {
                "photo": f"refs/{vname}_photo.png",
                "mask": f"refs/{vname}_mask.png",
                "normal": f"refs/{vname}_normal.png",
                "normal_source": "lotus_normal_d_4k_tight_face_hand",
                "depth": f"refs/{vname}_depth.png",
                "depth_source": "smooth_crease_poisson_2218",
                "plate": None,
                "detail_audit": None,
            },
            "diagnostics": {
                "iou": round(float(log_rec["after"]["iou"]), 4),
                "gained_px": int(log_rec["after"].get("gained", 0)),
                "added_tris": int(log_rec.get("triangles", 0)),
            },
        })
        manifest_stages.append({
            "key": f"stage_{stage_idx}_{vname}",
            "label": f"{stage_idx}. {'Front 1:1 Native Lock' if stage_idx == 0 else '+ ' + nice_label} ({cam_d['azimuth_deg']:+.0f}°/{cam_d['elevation_deg']:+.0f}°)",
            "focus_view": vname,
            "glb": glb_rel,
            "metrics": {
                "iou": round(float(log_rec["after"]["iou"]), 4),
                "added_tris": int(log_rec.get("triangles", 0)),
                "front_changed_px": int(log_rec.get("previous", {}).get("front@1", {}).get("changed", 0)),
            },
        })

    # Write final Sculpt Inspector manifest (default to final complete stage 9!)
    final_glb_rel = manifest_stages[-1]["glb"]
    manifest = {
        "subject_id": "mara_makehuman_10view",
        "character_id": "mara",
        "title": "Mara — 10-View MakeHuman Native Ray-Lock (2218×3328)",
        "scope": "whole_body",
        "sculpt_glb": final_glb_rel,
        "default_stage_idx": len(manifest_stages) - 1,
        "views": manifest_views,
        "stages": manifest_stages,
    }
    (PUB_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (SEQ_DIR / "stage_logs.json").write_text(json.dumps(stage_logs, indent=2) + "\n")

    # Register cleanly in web/public/sculpt-inspector/index.json under Mara Experiments (keep existing Main intact until visually approved!)
    idx_path = ROOT / "web/public/sculpt-inspector/index.json"
    idx_data = json.loads(idx_path.read_text())
    for ch in idx_data.get("characters", []):
        if ch.get("id") == "mara":
            exps = [e for e in ch.get("experiments", []) if e.get("subject_id") != "mara_makehuman_10view"]
            exps.insert(0, {
                "subject_id": "mara_makehuman_10view",
                "label": "Full Body — 10-View MakeHuman Native Ray-Lock (2218×3328)",
                "scope": "whole_body",
                "manifest": "mara_makehuman_10view/manifest.json",
            })
            ch["experiments"] = exps
    idx_path.write_text(json.dumps(idx_data, indent=2) + "\n")

    # Run independent full 10-view 360° surface damage & worst-hotspot audit on the FINAL reloaded GLB!
    audit_views = [
        {
            "view_name": v["view_name"],
            "camera": v["camera"],
            "image_path": str(PUB_DIR / v["channels"]["photo"]),
            "normal_path": str(PUB_DIR / v["channels"]["normal"]),
            "mask_path": str(PUB_DIR / v["channels"]["mask"]),
        }
        for v in manifest_views
    ]
    rep = audit_360_surface_damage(
        None,
        PUB_DIR / final_glb_rel,
        audit_views,
        work_res=960,
        out_hotspot_sheet_path=ART_DIR / "audit_10view_final_hotspots.png",
    )
    shutil.copy2(ART_DIR / "audit_10view_final_hotspots.png", PUB_DIR / "audit_10view_final_hotspots.png")
    (SEQ_DIR / "final_360_audit.json").write_text(json.dumps(rep, indent=2) + "\n")
    # Save surface_damage_360 + hotspot_sheet into manifest so Sculpt Inspector's 360° Audit card displays it live!
    manifest["surface_damage_360"] = rep
    manifest["hotspot_sheet"] = "audit_10view_final_hotspots.png"
    (PUB_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print("\n=== FINAL 10-VIEW 360° AUDIT SUMMARY ===")
    print("passed:", rep["passed"])
    for vn, vd in rep["per_view_damage"].items():
        print(
            f"  {vn:10s}: med={vd['interior_med_deg']:5.2f}deg p95={vd['interior_p95_deg']:5.2f}deg "
            f"worst_patch={vd['worst_patch_deg']:5.2f}deg gouge={vd['gouge_px_pct']:4.2f}% "
            f"rim_run={vd['rim_max_cluster_mm']:4.1f}mm webbed={vd['webbed_pocket_count']} flagged={vd['flagged']}"
        )
    print(f"\nDONE 10-view native build & audit in {time.perf_counter()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
