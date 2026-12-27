"""Incremental, bit-exact 1:1 native (2218x3328) Front-locked spiraling sculpt for Mara.

Follows the exact one-view-at-a-time discipline:
  - Stage 0 (`front`): Locks native 1:1 (2218x3328) `Sequence(..., rim=True)` using the
    pose-fitted watertight GNM arm-reach prior (`mannequin_pose_fitted.glb`) and
    crease-only Poisson relaxation (`gn > 0.36`, `lam_body=1e-6`, `lam_feet=1.2e-5`).
  - Stage k (`1..9`): Solves exact rigid 5-DOF camera `(az, el, scale, tx, tz)` against
    the locked prefix's core body (`head + torso + legs`) so alignment matches the actual
    locked Front surface, commits strictly behind all previously locked rays via
    `Sequence.add()`, verifies `front@1 changed == 0` AND `front@2 changed == 0`,
    publishes all stages `0..k` to Sculpt Inspector (`mara_makehuman_10view`), runs
    `audit_360_surface_damage` across committed views, and renders labeled full + zoomed
    visual inspection sheets.

Usage:
  THRUM_OFFLINE=1 .venv/bin/python -P scripts/run_mara_makehuman_incremental.py --through 1
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont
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
from depth.rays import View
from depth.section import raster_camera
from sculpt.sequence import Sequence, front_camera
from scripts.build_mara_makehuman_guides import build_makehuman_pose_rotvecs
from thrum_pipeline.sculpt.lbs_torch import DifferentiableGNMBody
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
INC_DIR = OUT / "incremental_seq"
PUB_DIR = ROOT / "web/public/sculpt-inspector/mara_makehuman_10view"
ART_DIR = Path(
    "/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/showcase/mara_makehuman_10view"
)

SPIRAL_ORDER = [
    ("front", "Front (0°)"),
    ("front_west", "Front West"),
    ("front_east", "Front East"),
    ("above", "Above (+Pitch)"),
    ("below", "Below (-Pitch)"),
    ("west", "West Profile (+90°)"),
    ("east", "East Profile (-90°)"),
    ("back_west", "Back West"),
    ("back_east", "Back East"),
    ("back", "Back (180°)"),
]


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


def ensure_pose_fitted_mannequin(solved: dict) -> tuple[np.ndarray, np.ndarray]:
    """Load or build the pose-fitted watertight GNM mannequin (matches Front/East/West/Back arm reach)."""
    cached_glb = OUT / "mannequin_pose_fitted.glb"
    if cached_glb.is_file():
        m = trimesh.load(str(cached_glb), force="mesh")
        return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int32)

    gnm_fit = np.load(ROOT / "workspace/m0d-gnm-prediction/mara_gnm_fit.npz")
    body = DifferentiableGNMBody(device="cpu")
    beta = torch.tensor(gnm_fit["body_identity"], dtype=torch.float32)
    v_rest, j_rest = body.evaluate_neutral(beta)
    joint_names = tuple(body.adapter.control_joint_names)
    base_rv = build_makehuman_pose_rotvecs(joint_names).numpy()
    jidx = {n: i for i, n in enumerate(joint_names)}
    skin = body.skin_mask_np
    raw_faces = body.skin_triangles_np.astype(np.int32)
    used_v, inv_f = np.unique(raw_faces.ravel(), return_inverse=True)
    faces = inv_f.reshape(-1, 3).astype(np.int32)

    ws, hs = 240, 360
    cal_cams, cal_masks = {}, {}
    for vn in ("front", "east", "west", "back"):
        m_full = np.asarray(Image.open(MAPS_DIR / f"{vn}_mask.png").convert("L")) > 127
        cal_masks[vn] = cv2.resize(m_full.astype(np.uint8) * 255, (ws, hs), interpolation=cv2.INTER_NEAREST) > 127
        cal_cams[vn] = CameraModel.from_orbit_dict(solved["views"][vn]["camera"], width=ws, height=hs)

    al = solved["mannequin_align"]

    def make_verts_bl(params):
        arm_y, arm_z, elb_x, elb_y, elb_z, leg_z, sc, dy = [float(x) for x in params]
        rv = base_rv.copy()
        rv[jidx["left_arm"]] += np.deg2rad([0.0, arm_y, arm_z])
        rv[jidx["right_arm"]] += np.deg2rad([0.0, -arm_y, -arm_z])
        rv[jidx["left_elbow"]] += np.deg2rad([elb_x, elb_y, elb_z])
        rv[jidx["right_elbow"]] += np.deg2rad([elb_x, -elb_y, -elb_z])
        rv[jidx["left_leg"]] += np.deg2rad([0.0, 0.0, leg_z])
        rv[jidx["right_leg"]] += np.deg2rad([0.0, 0.0, -leg_z])
        with torch.no_grad():
            v_gl = body.pose_lbs(v_rest, j_rest, torch.from_numpy(rv.astype(np.float32)))
        v_all = v_gl.detach().cpu().numpy().astype(np.float64)
        y_min, y_max = float(v_all[skin, 1].min()), float(v_all[skin, 1].max())
        x_mid = 0.5 * (float(v_all[skin, 0].min()) + float(v_all[skin, 0].max()))
        z_torso = float(np.median(v_all[skin & (np.abs(v_all[:, 0]) < 0.15), 2]))
        v_np = v_all[used_v] - np.array([x_mid, 0.5 * (y_min + y_max), z_torso], dtype=np.float64)
        v_bl = gnm_yup_to_blender_zup_np(v_np)
        return v_bl * sc + np.array([float(al["dx_m"]), 0.0, float(al["dz_m"]) + dy], dtype=np.float64)

    def loss_fn(params):
        v_bl = make_verts_bl(params)
        tot = 0.0
        wts = {"front": 2.0, "back": 1.2, "east": 1.4, "west": 1.0}
        for vn, w in wts.items():
            tb, _ = rasterize_triangle_id_and_depth(v_bl, faces, cal_cams[vn])
            hit = tb >= 0
            m = cal_masks[vn]
            tot += w * (1.0 - float((hit & m).sum()) / max(1, int((hit | m).sum())))
        return tot / sum(wts.values())

    x0 = np.array([12.82, -3.15, 13.64, -6.51, 19.08, -0.31, float(al["scale"]), 0.0], dtype=np.float64)
    steps = np.array([6.0, 5.0, 5.0, 5.0, 6.0, 2.0, 0.01, 0.01], dtype=np.float64)
    simp = np.tile(x0, (len(x0) + 1, 1))
    for k in range(len(x0)):
        simp[k + 1, k] += steps[k]
    res = minimize(loss_fn, x0=x0, method="Nelder-Mead", options={"initial_simplex": simp, "maxiter": 40})
    v_bl_opt = make_verts_bl(res.x)
    v_gl_opt = np.column_stack([v_bl_opt[:, 0], v_bl_opt[:, 2], -v_bl_opt[:, 1]]).astype(np.float64)
    trimesh.Trimesh(vertices=v_gl_opt.astype(np.float32), faces=faces, process=False).export(str(cached_glb))
    print(f"[Saved pose-fitted mannequin prior] {cached_glb} (loss={res.fun:.4f})", flush=True)
    return v_gl_opt, faces


def render_macro_depth(v_gltf: np.ndarray, faces: np.ndarray, cam_depth: Camera, target_mask: np.ndarray) -> np.ndarray:
    H, W = target_mask.shape
    sw, sh = W // 3, H // 3
    cam_s = Camera(
        cam_depth.R,
        cam_depth.scale * (sw / float(W)),
        np.array(
            [cam_depth.offset[0] * (sw / float(W)), cam_depth.offset[1] * (sh / float(H)), cam_depth.offset[2]],
            dtype=np.float64,
        ),
    )
    hit, _, z_s = raster_camera(cam_s, cam_s.project(v_gltf), faces.astype(np.int32), sw, sh)
    valid = hit >= 0
    if not np.any(valid):
        return np.zeros((H, W), dtype=np.float64)
    _, nn = distance_transform_edt(~valid, return_indices=True)
    z_fill = z_s[nn[0], nn[1]].astype(np.float32)
    z_sm = cv2.GaussianBlur(z_fill, (0, 0), sigmaX=6.0)
    return cv2.resize(z_sm, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float64)


def solve_crease_only_heightfield(
    n_cam: np.ndarray,
    mask: np.ndarray,
    px_per_m: float,
    z_macro: np.ndarray,
    *,
    lam_body: float = 1.0e-6,
    lam_feet: float = 1.2e-5,
) -> np.ndarray:
    """1:1 native smooth-crease Poisson heightfield (keeps face/hands/knees unweighted & razor-sharp)."""
    H, W = mask.shape
    step_m = 1.0 / float(px_per_m)
    n_f = n_cam.astype(np.float64)
    n_f /= np.maximum(1e-6, np.linalg.norm(n_f, axis=-1, keepdims=True))
    nz = np.maximum(0.14, n_f[..., 2])
    p_m = np.clip(-n_f[..., 0] / nz, -7.5, 7.5) * step_m
    q_m = np.clip(n_f[..., 1] / nz, -7.5, 7.5) * step_m

    ys, xs = np.nonzero(mask)
    n_pix = len(xs)
    idx = np.full((H, W), -1, dtype=np.int32)
    idx[ys, xs] = np.arange(n_pix, dtype=np.int32)
    hx = mask[:, :-1] & mask[:, 1:]
    hy_i, hx_j = np.nonzero(hx)
    vy = mask[:-1, :] & mask[1:, :]
    vy_i, vx_j = np.nonzero(vy)
    u_all = np.concatenate([idx[hy_i, hx_j], idx[vy_i, vx_j]])
    v_all = np.concatenate([idx[hy_i, hx_j + 1], idx[vy_i + 1, vx_j]])
    g_all = np.concatenate(
        [0.5 * (p_m[hy_i, hx_j] + p_m[hy_i, hx_j + 1]), 0.5 * (q_m[vy_i, vx_j] + q_m[vy_i + 1, vx_j])]
    )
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

    # Relax ONLY genuine steep occlusion creases (gn > 0.36) so eyelids, lips, nostrils, knees stay 100% exact
    w_data = np.where(gn_all > 0.36, np.maximum(0.20, 1.0 / (1.0 + ((gn_all - 0.36) / 0.24) ** 2)), 1.0)
    w_smooth = 0.08 * (np.clip((gn_all - 0.36) / 0.30, 0.0, 1.0) ** 2)

    bh = max(1.0, float(ys.max() - ys.min()))
    yf = (ys - ys.min()) / bh
    lam = np.where(yf > 0.92, lam_feet, lam_body)
    A = (G.T @ (sparse.diags(w_data + w_smooth, format="csr") @ G)) + sparse.diags(lam, format="csr")
    b = (G.T @ (w_data * g_all)) + lam * z_macro[ys, xs]
    z_sol = spsolve(A.tocsc(), b)
    z_img = np.zeros((H, W), dtype=np.float32)
    z_img[ys, xs] = z_sol.astype(np.float32)
    return z_img


def refine_camera_against_locked_core(
    surface,
    init_cam: dict,
    vname: str,
    mask_full: np.ndarray,
    n_cam_full: np.ndarray,
) -> tuple[dict, dict]:
    """Fine-tune rigid camera `(az, el, scale, tx, tz)` against the LOCKED prefix's core body (`head+torso+legs`).

    Bounded tightly around the closed-mannequin solution (`±8 deg az`, `±4 deg el`, `±4% scale`, `±5 cm tx/tz`)
    so side views can never drift back toward Front while front-hemisphere views snap dead-on to the locked core!
    """
    v_bl = gnm_yup_to_blender_zup_np(np.asarray(surface.xyz, dtype=np.float64))
    f_all = np.asarray(surface.faces, dtype=np.int32)
    vn_bl = compute_vertex_normals(v_bl, f_all)
    f_sub = f_all[:: max(1, len(f_all) // 250_000)]

    ws, hs = 300, 450
    m_s = cv2.resize(mask_full.astype(np.uint8) * 255, (ws, hs), interpolation=cv2.INTER_NEAREST) > 127
    n_s = cv2.resize(n_cam_full.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)
    n_s /= np.maximum(1e-6, np.linalg.norm(n_s, axis=-1, keepdims=True))

    yy, xx = np.mgrid[:hs, :ws]
    core_zone = (xx >= 0.28 * ws) & (xx <= 0.72 * ws) & (yy <= 0.87 * hs)

    az0 = float(init_cam["azimuth_deg"])
    el0 = float(init_cam["elevation_deg"])
    sc0 = float(init_cam["ortho_scale_m"])
    tb0 = np.asarray(init_cam.get("target_blender_m", [0.0, 0.0, 0.0]), dtype=np.float64)

    def build_cd(p):
        az = float(np.clip(p[0], az0 - 8.0, az0 + 8.0))
        el = float(np.clip(p[1], el0 - 4.0, el0 + 4.0))
        sf = float(np.clip(p[2], 0.96, 1.04))
        dtx = float(np.clip(p[3], -0.05, 0.05))
        dtz = float(np.clip(p[4], -0.05, 0.05))
        az_r = np.deg2rad(az)
        c_right = np.array([np.cos(az_r), np.sin(az_r), 0.0], dtype=np.float64)
        tb = tb0 + c_right * dtx + np.array([0.0, 0.0, dtz], dtype=np.float64)
        tg = np.array([tb[0], tb[2], -tb[1]], dtype=np.float64)
        cd = dict(init_cam)
        cd["azimuth_deg"] = az
        cd["elevation_deg"] = el
        cd["ortho_scale_m"] = sc0 * sf
        cd["target_blender_m"] = tb.tolist()
        cd["target_gltf_m"] = tg.tolist()
        return cd

    def eval_p(p):
        cd = build_cd(p)
        cam = CameraModel.from_orbit_dict(cd, width=ws, height=hs)
        tb_id, _ = rasterize_triangle_id_and_depth(v_bl, f_sub, cam)
        hit = tb_id >= 0
        both = hit & m_s & core_zone
        if int(both.sum()) < 600:
            return 200.0, cd, {"core_iou": 0.0, "core_med_deg": 99.0}
        iou = float(both.sum()) / max(1, int(((hit | m_s) & core_zone).sum()))
        hy, hx = np.nonzero(both)
        tv = f_sub[tb_id[hy, hx]]
        sn = unit_vectors(cam.world_normals_to_cam(unit_vectors(vn_bl[tv[:, 0]] + vn_bl[tv[:, 1]] + vn_bl[tv[:, 2]])))
        nr = n_s[hy, hx]
        ok = (sn[:, 2] > 0.35) & (nr[:, 2] > 0.35)
        if not np.any(ok):
            return 180.0, cd, {"core_iou": round(iou, 4), "core_med_deg": 90.0}
        med = float(np.median(np.rad2deg(np.arccos(np.clip(np.sum(sn[ok] * nr[ok], axis=-1), -1.0, 1.0)))))
        loss = med + 35.0 * (1.0 - iou) + 0.08 * abs(cd["azimuth_deg"] - az0)
        return loss, cd, {"core_iou": round(iou, 4), "core_med_deg": round(med, 2)}

    x0 = np.array([az0, el0, 1.0, 0.0, 0.0], dtype=np.float64)
    _, _, st_before = eval_p(x0)
    steps = np.array([3.0, 1.5, 0.015, 0.025, 0.025], dtype=np.float64)
    simp = np.tile(x0, (len(x0) + 1, 1))
    for k in range(len(x0)):
        simp[k + 1, k] += steps[k]
    res = minimize(lambda p: eval_p(p)[0], x0=x0, method="Nelder-Mead", options={"initial_simplex": simp, "maxiter": 65})
    _, best_cd, st_after = eval_p(res.x)
    st_after["before_med_deg"] = st_before["core_med_deg"]
    st_after["before_iou"] = st_before["core_iou"]
    return best_cd, st_after


def export_surface_glb(surface, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(
        vertices=np.asarray(surface.xyz, dtype=np.float32),
        faces=np.asarray(surface.faces, dtype=np.int32),
        process=False,
    ).export(str(out_path))


def _font(size: int = 15):
    for p in ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf"):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_clay_and_normal(v_bl, f_all, vn_bl, cam_dict, width, height):
    cam = CameraModel.from_orbit_dict(cam_dict, width=width, height=height)
    tb, _ = rasterize_triangle_id_and_depth(v_bl, f_all, cam)
    hit = tb >= 0
    clay = np.full((height, width, 3), 26, dtype=np.uint8)
    nrgb = np.zeros((height, width, 3), dtype=np.uint8)
    if not np.any(hit):
        return clay, nrgb
    hy, hx = np.nonzero(hit)
    tv = f_all[tb[hy, hx]]
    nw = unit_vectors(vn_bl[tv[:, 0]] + vn_bl[tv[:, 1]] + vn_bl[tv[:, 2]])
    nc = unit_vectors(cam.world_normals_to_cam(nw))
    vis = np.stack([-nc[:, 0], nc[:, 1], nc[:, 2]], axis=-1)
    nrgb[hy, hx] = np.clip((vis * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    key = np.array([0.45, 0.58, 0.68]); key /= np.linalg.norm(key)
    fill = np.array([-0.62, 0.25, 0.74]); fill /= np.linalg.norm(fill)
    rim = np.array([0.0, 0.50, -0.86]); rim /= np.linalg.norm(rim)
    nd_k = np.maximum(0.0, nc @ key)
    nd_f = np.maximum(0.0, nc @ fill)
    nd_r = np.maximum(0.0, 1.0 - np.abs(nc[:, 2])) ** 2.2 * np.maximum(0.15, nc @ rim + 0.35)
    base = np.array([194.0, 189.0, 183.0])
    lit = base * (0.14 + 0.76 * nd_k[:, None]) + np.array([150.0, 170.0, 198.0]) * (0.22 * nd_f[:, None]) + np.array([225.0, 232.0, 245.0]) * (0.28 * nd_r[:, None])
    clay[hy, hx] = np.clip(lit, 0, 255).astype(np.uint8)
    return clay, nrgb


def label_tile(img: np.ndarray, text: str, bar_h: int = 24) -> np.ndarray:
    H, W = img.shape[:2]
    canvas = np.full((H + bar_h, W, 3), 18, dtype=np.uint8)
    canvas[bar_h:] = img
    pil = Image.fromarray(canvas)
    ImageDraw.Draw(pil).text((8, 4), text, fill=(238, 242, 248), font=_font(14))
    return np.asarray(pil)


def render_stage_proof_sheet(manifest: dict, glb_path: Path, out_png: Path, committed_views: list[str]) -> None:
    """Render full-body + zoomed crops for the committed views with every column labeled on every row."""
    scene = trimesh.load(str(glb_path), force="mesh")
    v_bl = gnm_yup_to_blender_zup_np(np.asarray(scene.vertices, dtype=np.float64))
    f_all = np.asarray(scene.faces, dtype=np.int32)
    vn_bl = compute_vertex_normals(v_bl, f_all)
    vmap = {v["view_name"]: v for v in manifest["views"]}

    zw, zh = 1109, 1664
    hi_cache = {}
    for vn in committed_views:
        v = vmap[vn]
        ph = cv2.resize(np.asarray(Image.open(PUB_DIR / v["channels"]["photo"]).convert("RGB")), (zw, zh), interpolation=cv2.INTER_AREA)
        nr = cv2.resize(np.asarray(Image.open(PUB_DIR / v["channels"]["normal"]).convert("RGB")), (zw, zh), interpolation=cv2.INTER_AREA)
        cl, sn = render_clay_and_normal(v_bl, f_all, vn_bl, v["camera"], zw, zh)
        hi_cache[vn] = (ph, nr, sn, cl)

    rows_spec = [
        ("front", "Front Full Body", (0.0, 0.0, 1.0, 1.0), (280, 420)),
        ("front", "Front Face Zoom", (0.37, 0.04, 0.63, 0.21), (320, 320)),
        ("front", "Front Left Hand Zoom", (0.76, 0.16, 0.99, 0.36), (320, 320)),
        ("front", "Front Right Hand Zoom", (0.01, 0.16, 0.24, 0.36), (320, 320)),
        ("front", "Front Bust/Elbows/Armpits", (0.18, 0.20, 0.82, 0.45), (320, 260)),
    ]
    if "front_west" in committed_views:
        rows_spec += [
            ("front_west", "F-W Full Body", (0.0, 0.0, 1.0, 1.0), (280, 420)),
            ("front_west", "F-W Face & Cheek Zoom", (0.35, 0.04, 0.63, 0.21), (320, 320)),
            ("front_west", "F-W Torso/Armpit/Hands", (0.16, 0.18, 0.84, 0.46), (320, 260)),
            ("front_west", "F-W Pelvis/Legs/Feet", (0.28, 0.44, 0.72, 0.98), (280, 340)),
        ]

    # Normalize every row to 4 columns of width 320
    rendered_rows = []
    for vn, title, (x0, y0, x1, y1), (_, out_h) in rows_spec:
        ph, nr, sn, cl = hi_cache[vn]
        def cb(im):
            sub = im[int(y0 * zh) : int(y1 * zh), int(x0 * zw) : int(x1 * zw)]
            return cv2.resize(sub, (320, out_h), interpolation=cv2.INTER_AREA)
        rendered_rows.append(
            np.concatenate(
                [
                    label_tile(cb(ph), f"{title} | Ref Photo"),
                    label_tile(cb(nr), f"{title} | Ref Normal"),
                    label_tile(cb(sn), f"{title} | Sculpt Normal"),
                    label_tile(cb(cl), f"{title} | Sculpt Clay"),
                ],
                axis=1,
            )
        )
    Image.fromarray(np.concatenate(rendered_rows, axis=0)).save(out_png)
    print(f"Wrote {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, default=1, help="Commit views 0..N (inclusive, 0=front, 1=front_west, ...)")
    args = parser.parse_args()
    max_stage = max(0, min(len(SPIRAL_ORDER) - 1, int(args.through)))

    t0 = time.perf_counter()
    INC_DIR.mkdir(parents=True, exist_ok=True)
    PUB_DIR.mkdir(parents=True, exist_ok=True)
    (PUB_DIR / "refs").mkdir(exist_ok=True)
    (PUB_DIR / "steps").mkdir(exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    solved = json.loads((OUT / "solved_cameras.json").read_text())
    v_prior_gl, f_prior = ensure_pose_fitted_mannequin(solved)

    for vn, _ in SPIRAL_ORDER:
        shutil.copy2(VIEWS_DIR / f"{vn}.png", PUB_DIR / f"refs/{vn}_photo.png")
        shutil.copy2(MAPS_DIR / f"{vn}_mask.png", PUB_DIR / f"refs/{vn}_mask.png")
        shutil.copy2(MAPS_DIR / f"{vn}_normal.png", PUB_DIR / f"refs/{vn}_normal.png")
        shutil.copy2(MAPS_DIR / f"{vn}_depth.png", PUB_DIR / f"refs/{vn}_depth.png")

    seq: Sequence | None = None
    manifest_views = []
    manifest_stages = []
    committed_names = []
    stage_logs = {}

    for stage_idx in range(max_stage + 1):
        vn, nice_lbl = SPIRAL_ORDER[stage_idx]
        t_s = time.perf_counter()
        mask = np.asarray(Image.open(MAPS_DIR / f"{vn}_mask.png").convert("L")) > 127
        n_rgb = np.asarray(Image.open(MAPS_DIR / f"{vn}_normal.png").convert("RGB"))
        H, W = mask.shape
        n_cam = decode_normal_map(n_rgb, blur_sigma=0.0 if stage_idx == 0 else 0.15)
        cam_d = dict(solved["views"][vn]["camera"])
        cam_d["width"], cam_d["height"] = W, H

        if stage_idx == 0:
            cam_raw = orbit_dict_to_depth_camera(cam_d, W, H)
            z_mac = render_macro_depth(v_prior_gl, f_prior, cam_raw, mask)
            z_front = solve_crease_only_heightfield(n_cam, mask, cam_raw.scale, z_mac, lam_body=1.0e-6, lam_feet=1.2e-5)
            m_clean = mask.copy()
            m_clean[0, :] = m_clean[-1, :] = m_clean[:, 0] = m_clean[:, -1] = False
            fv = front_camera(
                View(
                    "front",
                    cam_raw,
                    np.where(m_clean, z_front, 0.0).astype(np.float32),
                    m_clean,
                    np.where(m_clean[..., None], n_cam, np.array([0.0, 0.0, 1.0], np.float32)).astype(np.float32),
                    foreground=m_clean,
                )
            )
            seq = Sequence(fv, span=0.65, subpixel=True, rim=True)
            log_rec = seq.log[-1]
            cam_ref_stats = {"core_iou": 1.0, "core_med_deg": 0.0}
            hand_z = z_front[m_clean & (np.arange(W)[None, :] > 0.78 * W)]
            foot_z = z_front[m_clean & (np.arange(H)[:, None] > 0.92 * H)]
            print(
                f"[Stage 0 front] LOCKED 1:1 native (rim=True, {len(seq.surface.xyz):,} verts, {len(seq.surface.faces):,} tris) | "
                f"z_med={np.median(z_front[m_clean])*100:+.1f}cm hand_z={np.median(hand_z)*100:+.1f}cm foot_max={foot_z.max()*100:+.1f}cm "
                f"in {time.perf_counter()-t_s:.1f}s",
                flush=True,
            )
        else:
            assert seq is not None
            # Fine-tune rigid camera against locked prefix core (prevents 2cm shift error on F-W/F-E/Above/Below!)
            if vn in ("front_west", "front_east", "above", "below"):
                cam_d, cam_ref_stats = refine_camera_against_locked_core(seq.surface, cam_d, vn, mask, n_cam)
                print(
                    f"  [{vn} cam refine] az={cam_d['azimuth_deg']:+.1f} el={cam_d['elevation_deg']:+.1f} | "
                    f"core_med {cam_ref_stats['before_med_deg']:.2f} -> {cam_ref_stats['core_med_deg']:.2f}deg "
                    f"(core_IoU {cam_ref_stats['before_iou']:.3f} -> {cam_ref_stats['core_iou']:.3f})",
                    flush=True,
                )
            else:
                cam_ref_stats = dict(solved["views"][vn]["stats"])

            cam_depth = orbit_dict_to_depth_camera(cam_d, W, H)
            z_mac = render_macro_depth(v_prior_gl, f_prior, cam_depth, mask)
            z_v = solve_crease_only_heightfield(n_cam, mask, cam_depth.scale, z_mac, lam_body=1.5e-6, lam_feet=1.5e-5)

            ok_ov, d_ov, m_ov = acc_project(seq.front, cam_depth, seq.mesh, mask)
            ov_core = (
                ok_ov
                & mask
                & (n_cam[..., 2] > 0.45)
                & (m_ov[..., 2] > 0.45)
                & (np.sum(n_cam * m_ov, axis=-1) > 0.85)
            )
            z_bias = float(np.clip(np.median(d_ov[ov_core] - z_v[ov_core]), -0.03, 0.03)) if int(ov_core.sum()) >= 4000 else 0.0

            m_clean = mask.copy()
            m_clean[0, :] = m_clean[-1, :] = m_clean[:, 0] = m_clean[:, -1] = False
            vrec = View(
                vn,
                cam_depth,
                np.where(m_clean, z_v + z_bias, 0.0).astype(np.float32),
                m_clean,
                np.where(m_clean[..., None], n_cam, np.array([0.0, 0.0, 1.0], np.float32)).astype(np.float32),
                foreground=m_clean,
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
            f1_chg = int(log_rec["previous"]["front@1"]["changed"])
            f2_chg = int(log_rec["previous"]["front@2"]["changed"])
            assert f1_chg == 0 and f2_chg == 0, f"FRONT LOCK VIOLATED: front@1={f1_chg}, front@2={f2_chg}"
            print(
                f"[Stage {stage_idx} {vn:10s}] cam=({cam_d['azimuth_deg']:+.1f}/{cam_d['elevation_deg']:+.1f}deg) "
                f"bias={z_bias*100:+.1f}cm post_IoU={log_rec['after']['iou']:.3f} "
                f"(+{log_rec['triangles']:,} tris, front@1={f1_chg}, front@2={f2_chg}) in {time.perf_counter()-t_s:.1f}s",
                flush=True,
            )

        committed_names.append(vn)
        glb_rel = f"steps/step_{stage_idx}_{vn}.glb"
        export_surface_glb(seq.surface, PUB_DIR / glb_rel)
        np.savez(INC_DIR / f"stage_{stage_idx}_{vn}_stamp.npz", q=seq.mesh[0], faces=seq.mesh[1], code=seq.mesh[2])
        stage_logs[vn] = {"camera": cam_d, "refine_stats": cam_ref_stats, "log": log_rec}

        manifest_views.append(
            {
                "view_name": vn,
                "label": f"{nice_lbl} ({cam_d['azimuth_deg']:+.0f}°/{cam_d['elevation_deg']:+.0f}°)",
                "view_kind": "primary" if stage_idx == 0 else "lock",
                "holdout": False,
                "camera": cam_d,
                "channels": {
                    "photo": f"refs/{vn}_photo.png",
                    "mask": f"refs/{vn}_mask.png",
                    "normal": f"refs/{vn}_normal.png",
                    "normal_source": "lotus_normal_d_4k_tight_face_hand",
                    "depth": f"refs/{vn}_depth.png",
                    "depth_source": "crease_only_poisson_2218",
                },
                "diagnostics": {"iou": round(float(log_rec["after"]["iou"]), 4)},
            }
        )
        manifest_stages.append(
            {
                "key": f"stage_{stage_idx}_{vn}",
                "label": f"{stage_idx}. {'Front 1:1 Native Lock' if stage_idx == 0 else '+ ' + nice_lbl} ({cam_d['azimuth_deg']:+.0f}°/{cam_d['elevation_deg']:+.0f}°)",
                "focus_view": vn,
                "glb": glb_rel,
            }
        )

    # Include remaining uncommitted views as reference-only preview angles in Sculpt Inspector
    for vn, nice_lbl in SPIRAL_ORDER[max_stage + 1 :]:
        cd = dict(solved["views"][vn]["camera"])
        cd["width"], cd["height"] = 2218, 3328
        manifest_views.append(
            {
                "view_name": vn,
                "label": f"{nice_lbl} ({cd['azimuth_deg']:+.0f}°/{cd['elevation_deg']:+.0f}°) [Pending]",
                "view_kind": "pending",
                "holdout": True,
                "camera": cd,
                "channels": {
                    "photo": f"refs/{vn}_photo.png",
                    "mask": f"refs/{vn}_mask.png",
                    "normal": f"refs/{vn}_normal.png",
                    "normal_source": "lotus_normal_d_4k_tight_face_hand",
                    "depth": f"refs/{vn}_depth.png",
                    "depth_source": "crease_only_poisson_2218",
                },
                "diagnostics": {},
            }
        )

    final_glb_rel = manifest_stages[-1]["glb"]
    final_glb = PUB_DIR / final_glb_rel
    manifest = {
        "subject_id": "mara_makehuman_10view",
        "character_id": "mara",
        "title": f"Mara — MakeHuman Native Ray-Lock (Stages 0..{max_stage})",
        "scope": "whole_body",
        "sculpt_glb": final_glb_rel,
        "default_stage_idx": len(manifest_stages) - 1,
        "lock_audit": {
            "mode": "sequential_perspective_lock",
            "lock_preserved": True,
            "front_normal_drift_deg": 0.0,
            "front_1x_changed": 0,
            "front_2x_changed": 0,
        },
        "views": manifest_views,
        "stages": manifest_stages,
    }

    # Audit ALL committed views on Stage 0 (baseline) and final stage (through max_stage)
    audit_views_committed = [
        {
            "view_name": v["view_name"],
            "camera": v["camera"],
            "image_path": str(PUB_DIR / v["channels"]["photo"]),
            "normal_path": str(PUB_DIR / v["channels"]["normal"]),
            "mask_path": str(PUB_DIR / v["channels"]["mask"]),
        }
        for v in manifest_views[: max_stage + 1]
    ]
    hs_name = f"audit_incremental_through_{max_stage}_hotspots.png"
    rep = audit_360_surface_damage(
        None,
        final_glb,
        audit_views_committed,
        work_res=960,
        out_hotspot_sheet_path=ART_DIR / hs_name,
    )
    shutil.copy2(ART_DIR / hs_name, PUB_DIR / hs_name)
    manifest["surface_damage_360"] = rep
    manifest["hotspot_sheet"] = hs_name
    (PUB_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (INC_DIR / f"stage_logs_through_{max_stage}.json").write_text(json.dumps(stage_logs, indent=2) + "\n")
    (INC_DIR / f"audit_through_{max_stage}.json").write_text(json.dumps(rep, indent=2) + "\n")

    # Also verify Stage 0 Front standalone to prove 0.00 deg regression after adding F-W!
    rep0 = audit_360_surface_damage(None, PUB_DIR / manifest_stages[0]["glb"], audit_views_committed[:1], work_res=960)

    print(f"\n=== INCREMENTAL AUDIT (THROUGH STAGE {max_stage}: {SPIRAL_ORDER[max_stage][0]}) ===")
    f0 = rep0["per_view_damage"]["front"]
    fN = rep["per_view_damage"]["front"]
    print(
        f"  FRONT LOCK CHECK: Stage 0 med={f0['interior_med_deg']:.2f}deg patch={f0['worst_patch_deg']:.2f}deg rim={f0['rim_max_cluster_mm']:.1f}mm "
        f"-> Stage {max_stage} med={fN['interior_med_deg']:.2f}deg patch={fN['worst_patch_deg']:.2f}deg rim={fN['rim_max_cluster_mm']:.1f}mm"
    )
    for vn, vd in rep["per_view_damage"].items():
        print(
            f"  {vn:10s}: med={vd['interior_med_deg']:5.2f}deg p95={vd['interior_p95_deg']:5.2f}deg "
            f"worst_patch={vd['worst_patch_deg']:5.2f}deg gouge={vd['gouge_px_pct']:4.2f}% "
            f"rim_run={vd['rim_max_cluster_mm']:4.1f}mm webbed={vd['webbed_pocket_count']} flagged={vd['flagged']}"
        )

    proof_png = ART_DIR / f"incremental_proof_through_{max_stage}.png"
    render_stage_proof_sheet(manifest, final_glb, proof_png, committed_names)
    print(f"DONE incremental build through stage {max_stage} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
