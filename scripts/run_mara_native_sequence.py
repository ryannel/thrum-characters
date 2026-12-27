"""Native 1:1 (2218x3328) Front-locked spiraling ray-lock builder for Mara.

Uses the exact smooth-crease masked Poisson heightfield for each view and commits
views one at a time through `pipeline/sculpt/sequence.py` (`Sequence`), which
enforces bit-exact first-hit immutability on every previously committed view
(both 1x and 2x subpixel + continuous front shadow envelope).
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "pipeline") not in sys.path:
    sys.path.insert(0, str(ROOT / "pipeline"))

from depth.camera import Camera
from sculpt.sequence import Sequence, front_camera
from thrum_pipeline.sculpt.normal_depth import decode_normal_map, integrate_normal_guided_depth
from thrum_pipeline.sculpt.people_locks import blender_zup_to_gnm_yup_np, gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    compute_vertex_normals,
    rasterize_triangle_id_and_depth,
    unit_vectors,
)
from thrum_pipeline.verify.likeness.camera_solve import extract_foreground_mask
from thrum_pipeline.verify.sculpt_fidelity.body_diagnostics import (
    audit_360_surface_damage,
    audit_mask_webbing,
)


def orbit_dict_to_depth_camera(cam_d: dict, width: int, height: int) -> Camera:
    """Convert an inspector orbit ortho camera dict (glTF Y-up) to `depth.camera.Camera`."""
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
    min_nz: float = 0.18,
    max_slope: float = 4.5,
) -> np.ndarray:
    """Solve 1:1 native masked smooth-crease Poisson heightfield in meters (+Z toward camera)."""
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

    rows = np.concatenate([np.arange(n_e, dtype=np.int32), np.arange(n_e, dtype=np.int32)])
    cols = np.concatenate([u_all, v_all])
    vals = np.concatenate([np.full(n_e, -1.0), np.full(n_e, 1.0)])
    G = sparse.csr_matrix((vals, (rows, cols)), shape=(n_e, n_pix))

    gx_n = cv2.Sobel(n_f.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_n = cv2.Sobel(n_f.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_n = cv2.GaussianBlur(np.sqrt(np.sum(gx_n * gx_n + gy_n * gy_n, axis=-1)), (5, 5), 1.0)
    gn_h = 0.5 * (grad_n[hy_i, hx_j] + grad_n[hy_i, hx_j + 1])
    gn_v = 0.5 * (grad_n[vy_i, vx_j] + grad_n[vy_i + 1, vx_j])
    gn_all = np.concatenate([gn_h, gn_v]).astype(np.float64)

    nz_h = np.minimum(n_f[hy_i, hx_j, 2], n_f[hy_i, hx_j + 1, 2])
    nz_v = np.minimum(n_f[vy_i, vx_j, 2], n_f[vy_i + 1, vx_j, 2])
    nz_all = np.concatenate([nz_h, nz_v])

    w_data = np.maximum(
        0.18,
        (1.0 / (1.0 + (gn_all / 0.22) ** 2)) * np.clip((nz_all - 0.06) / 0.28, 0.30, 1.0),
    )
    w_smooth = 0.14 * (np.clip((gn_all - 0.14) / 0.30, 0.0, 1.0) ** 2)

    A = (G.T @ (sparse.diags(w_data + w_smooth, format="csr") @ G)) + sparse.diags(
        np.full(n_pix, 1e-6, dtype=np.float64), format="csr"
    )
    b = G.T @ (w_data * g_all)
    z_sol = spsolve(A.tocsc(), b)
    z_sol -= float(np.median(z_sol))

    z_img = np.zeros((H, W), dtype=np.float32)
    z_img[ys, xs] = z_sol.astype(np.float32)
    return z_img


def clean_unwebbed_mask(photo_4k: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    m4 = extract_foreground_mask(photo_4k)
    m2 = cv2.resize(m4.astype(np.uint8) * 255, (target_w, target_h), interpolation=cv2.INTER_AREA) > 140
    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(m2.astype(np.uint8), connectivity=8)
    return lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))


def remask_normal(old_nrm_u8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = old_nrm_u8.copy()
    out[~mask] = 0
    missing = mask & (np.max(out, axis=-1) < 10)
    if np.any(missing):
        valid = mask & ~missing
        _, idx_nn = distance_transform_edt(~valid, return_indices=True)
        out[missing] = out[idx_nn[0][missing], idx_nn[1][missing]]
    return out


def make_sequence_view(name: str, cam: Camera, z_img: np.ndarray, n_cam: np.ndarray, mask: np.ndarray):
    # Ensure a 1-px border margin around mask as required by Sequence
    m = mask.copy()
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False
    z = np.where(m, z_img, 0.0).astype(np.float32)
    n = np.where(m[..., None], n_cam, np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float32)
    return SimpleNamespace(name=name, camera=cam, z=z, normal=n, foreground=m, valid=m)


def export_surface_glb(surface, out_path: Path) -> None:
    """Export Sequence surface (already in glTF Y-up meters) cleanly as float32 GLB."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Orient faces so median camera-facing normal points outward (+Z for front)
    v = np.asarray(surface.xyz, dtype=np.float32)
    f = np.asarray(surface.faces, dtype=np.int32)
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    mesh.export(str(out_path))


def main() -> None:
    t_all = time.perf_counter()
    ws = ROOT / "workspace/mara-fullbody-8view-4k"
    seq_dir = ws / "native_sequence"
    seq_dir.mkdir(parents=True, exist_ok=True)
    pub = ROOT / "web/public/sculpt-inspector/mara_sequence_spiral"
    art = Path("/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/showcase/mara_8view_4k")
    art.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((pub / "manifest.json").read_text())
    f_view_m = next(v for v in manifest["views"] if v["view_name"] == "front")
    fw_view_m = next(v for v in manifest["views"] if v["view_name"] == "front_west")

    # ------------------------------------------------------------------
    # STAGE 0: FROZEN & IMMUTABLY LOCKED 1:1 NATIVE FRONT (2218x3328)
    # ------------------------------------------------------------------
    f_mask = np.asarray(Image.open(pub / "refs/front_mask.png").convert("L")) > 127
    f_nrm_u8 = np.asarray(Image.open(pub / "refs/front_normal.png").convert("RGB"))
    H, W = f_mask.shape
    f_n_cam = decode_normal_map(f_nrm_u8, blur_sigma=0.2)
    f_cam_raw = orbit_dict_to_depth_camera(f_view_m["camera"], W, H)
    t0 = time.perf_counter()
    z_front = solve_smooth_crease_heightfield(f_n_cam, f_mask, f_cam_raw.scale)
    print(f"[Stage 0 Front] Solved smooth-crease native heightfield in {time.perf_counter()-t0:.1f}s")

    # Snap front camera to exact float32-representable pitch so GLB round-trips with 0 ULP drift!
    @dataclass(frozen=True)
    class ViewRec:
        name: str
        camera: Camera
        z: np.ndarray
        normal: np.ndarray
        foreground: np.ndarray
        valid: np.ndarray

    m_f = f_mask.copy()
    m_f[0, :] = m_f[-1, :] = m_f[:, 0] = m_f[:, -1] = False
    front_v = front_camera(
        ViewRec(
            name="front",
            camera=f_cam_raw,
            z=np.where(m_f, z_front, 0.0).astype(np.float32),
            normal=np.where(m_f[..., None], f_n_cam, np.array([0.0, 0.0, 1.0], np.float32)).astype(np.float32),
            foreground=m_f,
            valid=m_f,
        )
    )
    # Body physical span in meters (~1.75 m tall, torso width ~0.35 m -> span=0.45 m for ray search scale)
    span_m = 0.45
    t_seq = time.perf_counter()
    seq = Sequence(front_v, span=span_m, subpixel=True, rim=False)
    print(f"[Stage 0 Front] Sequence locked (1x + 2x subpixel + Shadow) in {time.perf_counter()-t_seq:.1f}s")
    print("  Stage 0 log:", json.dumps(seq.log[-1], indent=2))

    # Save & publish locked Stage 0
    s0_dir = seq_dir / "stage_0_front"
    s0_dir.mkdir(exist_ok=True)
    np.savez(s0_dir / "stamp.npz", q=seq.mesh[0], faces=seq.mesh[1], code=seq.mesh[2])
    s0_glb = s0_dir / "step_0_front.glb"
    export_surface_glb(seq.surface, s0_glb)
    shutil.copy2(s0_glb, pub / "steps/step_0_front.glb")
    print(f"  Exported locked Stage 0 GLB: {len(seq.surface.xyz):,} verts, {len(seq.surface.faces):,} tris ({s0_glb.stat().st_size/1e6:.2f} MB)")

    # ------------------------------------------------------------------
    # STAGE 1: FRONT-WEST (EXACT SOLVED CAMERA az=12.06deg, FRONT IMMUTABLY LOCKED!)
    # ------------------------------------------------------------------
    fw_photo_4k = np.asarray(Image.open(pub / "refs/front_west_photo.png").convert("RGB"))
    fw_nrm_old = np.asarray(Image.open(pub / "refs/front_west_normal.png").convert("RGB"))
    fw_mask = clean_unwebbed_mask(fw_photo_4k, W, H)
    fw_photo_2k = cv2.resize(fw_photo_4k, (W, H), interpolation=cv2.INTER_AREA)
    fw_web = audit_mask_webbing(fw_photo_2k, fw_mask)
    print(f"\n[Stage 1 F-W] Cleaned mask webbing audit: passed={fw_web['passed']} pockets={fw_web['pocket_count']}")
    assert fw_web["passed"], fw_web

    fw_nrm_clean = remask_normal(fw_nrm_old, fw_mask)
    fw_n_cam = decode_normal_map(fw_nrm_clean, blur_sigma=0.2)

    # Backup original F-W maps once and publish clean un-webbed F-W mask/normal/depth
    for fn in ("front_west_mask.png", "front_west_normal.png", "front_west_depth.png"):
        bak = ws / fn.replace(".png", "_pre_webfix_bak.png")
        if (ws / fn).is_file() and not bak.is_file():
            shutil.copy2(ws / fn, bak)

    _, fw_dep_u8 = integrate_normal_guided_depth(
        fw_n_cam, fw_mask, solve_max_side=2218, min_nz=0.18, max_slope=4.5, occlusion_aware=True
    )
    Image.fromarray((fw_mask.astype(np.uint8) * 255)).save(ws / "front_west_mask.png")
    Image.fromarray(fw_nrm_clean).save(ws / "front_west_normal.png")
    Image.fromarray(fw_dep_u8).save(ws / "front_west_depth.png")
    shutil.copy2(ws / "front_west_mask.png", pub / "refs/front_west_mask.png")
    shutil.copy2(ws / "front_west_normal.png", pub / "refs/front_west_normal.png")
    shutil.copy2(ws / "front_west_depth.png", pub / "refs/front_west_depth.png")

    # Use our empirically solved exact F-W camera (az=12.06deg, scale=1.32480m, target_gltf=[+0.0047, -0.0047, 0.0])
    fw_cam_solved_d = dict(fw_view_m["camera"])
    fw_cam_solved_d["azimuth_deg"] = 12.06
    fw_cam_solved_d["elevation_deg"] = 0.0
    fw_cam_solved_d["ortho_scale_m"] = 1.32480
    fw_cam_solved_d["target_gltf_m"] = [0.0047, -0.0047, 0.0]
    fw_cam_solved_d.pop("target_blender_m", None)

    fw_cam = orbit_dict_to_depth_camera(fw_cam_solved_d, W, H)
    t_fw = time.perf_counter()
    z_fw = solve_smooth_crease_heightfield(fw_n_cam, fw_mask, fw_cam.scale)
    print(f"[Stage 1 F-W] Solved smooth-crease native heightfield in {time.perf_counter()-t_fw:.1f}s")

    # Mean-anchor z_fw to the overlapping visible locked Front depth so the new sheet meets Front seamlessly!
    from depth.accumulate import project as acc_project
    ok_ov, d_ov, m_ov = acc_project(seq.front, fw_cam, seq.mesh, fw_mask)
    ov_core = ok_ov & fw_mask & (fw_n_cam[..., 2] > 0.45) & (np.sum(fw_n_cam * m_ov, axis=-1) > 0.85)
    z_bias = float(np.median(d_ov[ov_core] - z_fw[ov_core])) if np.any(ov_core) else 0.0
    z_fw_aligned = np.where(fw_mask, z_fw + z_bias, 0.0).astype(np.float32)
    print(f"[Stage 1 F-W] Calibrated z_bias={z_bias*1000:+.2f}mm on {int(ov_core.sum()):,} high-agreement overlap pixels")

    m_fw = fw_mask.copy()
    m_fw[0, :] = m_fw[-1, :] = m_fw[:, 0] = m_fw[:, -1] = False
    fw_v = ViewRec(
        name="front_west",
        camera=fw_cam,
        z=z_fw_aligned,
        normal=np.where(m_fw[..., None], fw_n_cam, np.array([0.0, 0.0, 1.0], np.float32)).astype(np.float32),
        foreground=m_fw,
        valid=m_fw,
    )

    t_add = time.perf_counter()
    fw_log = seq.add(
        fw_v,
        max_step=0.014,
        max_departure=0.065,
        tangents=True,
        reconcile=True,
        horizon=0.08,
        overlap=3,
        shrink=0,
    )
    print(f"[Stage 1 F-W] seq.add() finished & PASSED bit-exact Front immutability in {time.perf_counter()-t_add:.1f}s")
    print("  Stage 1 log:", json.dumps(fw_log, indent=2))

    # Save & publish Stage 1
    s1_dir = seq_dir / "stage_1_front_west"
    s1_dir.mkdir(exist_ok=True)
    np.savez(s1_dir / "stamp.npz", q=seq.mesh[0], faces=seq.mesh[1], code=seq.mesh[2])
    s1_glb = s1_dir / "step_1_front_west.glb"
    export_surface_glb(seq.surface, s1_glb)
    shutil.copy2(s1_glb, pub / "steps/step_1_front_west.glb")
    print(f"  Exported Stage 1 GLB: {len(seq.surface.xyz):,} verts, {len(seq.surface.faces):,} tris ({s1_glb.stat().st_size/1e6:.2f} MB)")

    # Update manifest: solved F-W camera + clean native Stage 1 label + default to Stage 1 so user sees it right away!
    fw_view_m["camera"] = fw_cam_solved_d
    fw_view_m["label"] = "Front West (+12° solved)"
    manifest["stages"][0]["label"] = "0. Front 1:1 Native Lock (2218×3328)"
    manifest["stages"][1]["label"] = "1. + Front West (+12° Native, Front Locked)"
    manifest["default_stage_idx"] = 1
    (pub / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # ------------------------------------------------------------------
    # INDEPENDENT EMPIRICAL VERIFICATION (RELOADED GLBs!)
    # ------------------------------------------------------------------
    view_specs = [
        {
            "view_name": "front",
            "camera": f_view_m["camera"],
            "image_path": str(pub / "refs/front_photo.png"),
            "normal_path": str(pub / "refs/front_normal.png"),
            "mask_path": str(pub / "refs/front_mask.png"),
        },
        {
            "view_name": "front_west",
            "camera": fw_cam_solved_d,
            "image_path": str(pub / "refs/front_west_photo.png"),
            "normal_path": str(pub / "refs/front_west_normal.png"),
            "mask_path": str(pub / "refs/front_west_mask.png"),
        },
    ]
    rep0 = audit_360_surface_damage(None, pub / "steps/step_0_front.glb", view_specs, work_res=1200)
    rep1 = audit_360_surface_damage(
        None,
        pub / "steps/step_1_front_west.glb",
        view_specs,
        work_res=1200,
        out_hotspot_sheet_path=art / "audit_stage1_fw_hotspots.png",
    )
    print("\n=== INDEPENDENT RELOADED GLB VERIFICATION ===")
    print("Stage 0 Front metrics:", json.dumps(rep0["per_view_damage"]["front"], indent=2))
    print("Stage 1 Front metrics:", json.dumps(rep1["per_view_damage"]["front"], indent=2))
    print("Stage 0 F-W metrics:  ", json.dumps(rep0["per_view_damage"]["front_west"], indent=2))
    print("Stage 1 F-W metrics:  ", json.dumps(rep1["per_view_damage"]["front_west"], indent=2))

    # Render visual overview + zoomed F-W Head, Torso/Armpit, Hands, + Unfamiliar +35deg Oblique Seam Check!
    s1_t = trimesh.load(str(pub / "steps/step_1_front_west.glb"), force="scene")
    g1 = next(iter(s1_t.geometry.values()))
    v1_bl = gnm_yup_to_blender_zup_np(np.asarray(g1.vertices, dtype=np.float64))
    f1 = np.asarray(g1.faces, dtype=np.int32)
    vn1 = compute_vertex_normals(v1_bl, f1)

    # Render at 1109x1664 for crisp inspection sheet
    ws_r, hs_r = W // 2, H // 2
    fw_p_r = cv2.resize(fw_photo_2k, (ws_r, hs_r), interpolation=cv2.INTER_AREA)
    fw_n_r = cv2.resize(fw_nrm_clean, (ws_r, hs_r), interpolation=cv2.INTER_AREA)
    fw_m_r = cv2.resize(fw_mask.astype(np.uint8) * 255, (ws_r, hs_r), interpolation=cv2.INTER_NEAREST) > 127
    fw_n_dec = decode_normal_map(fw_n_r, blur_sigma=0.2)

    def render_cam_panels(cd, ref_p=None, ref_n=None, ref_m=None):
        cd_b = dict(cd)
        if "target_blender_m" not in cd_b and "target_gltf_m" in cd_b:
            tg = cd_b["target_gltf_m"]
            cd_b["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]
        cm = CameraModel.from_orbit_dict(cd_b, width=ws_r, height=hs_r)
        tb, _ = rasterize_triangle_id_and_depth(v1_bl, f1, cm)
        hit = tb >= 0
        sn = np.zeros((hs_r, ws_r, 3), dtype=np.float32)
        hy, hx = np.nonzero(hit)
        tv = f1[tb[hy, hx]]
        nw = unit_vectors(vn1[tv[:, 0]] + vn1[tv[:, 1]] + vn1[tv[:, 2]])
        sn[hy, hx] = unit_vectors(cm.world_normals_to_cam(nw)).astype(np.float32)
        sn_vis = np.stack([-sn[..., 0], sn[..., 1], sn[..., 2]], axis=-1)
        sn_rgb = np.clip((sn_vis + 1.0) * 127.5, 0, 255).astype(np.uint8)
        sn_rgb[~hit] = 22
        ldir = unit_vectors(np.array([[0.45, 0.35, 0.82]]))[0]
        lit = np.clip(np.sum(sn * ldir[None, None, :], axis=-1) * 0.78 + 0.20, 0.05, 1.0)
        clay = np.where(hit[..., None], (lit[..., None] * np.array([205, 202, 198])).astype(np.uint8), 22)
        # Highlight newly added Stage-1 triangles (tri_id >= len(Stage0 faces)) in bright cyan on clay!
        n_f0 = len(seq.mesh[1]) - fw_log["triangles"]
        added_px = np.zeros((hs_r, ws_r), dtype=bool)
        added_px[hy, hx] = tb[hy, hx] >= n_f0
        contrib = clay.copy()
        contrib[added_px] = np.clip(contrib[added_px].astype(np.float32) * 0.45 + np.array([30, 210, 255]) * 0.55, 0, 255).astype(np.uint8)
        return sn_rgb, clay, contrib, hit, sn

    fw_sn, fw_clay, fw_contrib, fw_hit, fw_sn_vec = render_cam_panels(fw_cam_solved_d)
    # Also render unfamiliar +35deg oblique angle to inspect the Front -> F-W seam!
    ob_cd = dict(fw_cam_solved_d, azimuth_deg=35.0)
    ob_sn, ob_clay, ob_contrib, _, _ = render_cam_panels(ob_cd)

    # Error map on F-W
    both_fw = fw_hit & fw_m_r
    err_fw = np.where(both_fw, np.rad2deg(np.arccos(np.clip(np.sum(fw_sn_vec * fw_n_dec, axis=-1), -1.0, 1.0))), 0.0)
    t_e = np.clip(err_fw / 25.0, 0.0, 1.0)
    evis_fw = np.full((hs_r, ws_r, 3), 22, dtype=np.uint8)
    evis_fw[both_fw, 0] = np.clip(np.minimum(1.0, t_e[both_fw] * 2) * 235 + 20, 0, 255).astype(np.uint8)
    evis_fw[both_fw, 1] = np.clip(np.minimum(1.0, (1 - t_e[both_fw]) * 2) * 215 + 20, 0, 255).astype(np.uint8)
    evis_fw[both_fw, 2] = 35
    evis_fw[fw_hit & ~fw_m_r] = [240, 60, 160]  # Magenta = spill
    evis_fw[fw_m_r & ~fw_hit] = [60, 140, 255]  # Blue = missed

    def _tile(img, box, lbl, size=(320, 320)):
        y0, y1, x0, x1 = box
        t = cv2.resize(img[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, size[1] - 24), (size[0], size[1]), (16, 18, 22), -1)
        cv2.putText(t, lbl, (6, size[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (225, 236, 245), 1, cv2.LINE_AA)
        return t

    ys_r, xs_r = np.nonzero(fw_m_r)
    yt, yb = int(ys_r.min()), int(ys_r.max())
    bh = yb - yt
    hcx = int(np.median(xs_r[ys_r < yt + int(0.15 * bh)]))
    rows_out = []
    specs_rows = [
        ("FULL BODY F-W (+12deg) — Cyan = Newly Added F-W Geometry", (0, hs_r, 0, ws_r), (260, 390)),
        ("HEAD F-W (+12deg) — Left Temple/Ear Extension Behind Locked Front", (max(0, yt - 10), yt + int(0.16 * bh), max(0, hcx - int(0.085 * bh)), min(ws_r, hcx + int(0.085 * bh))), (320, 320)),
        ("UPPER TORSO + ARMS F-W (+12deg)", (yt + int(0.16 * bh), yt + int(0.46 * bh), int(ws_r * 0.14), int(ws_r * 0.86)), (360, 280)),
        ("UNFAMILIAR +35deg OBLIQUE SEAM CHECK (Head) — Cyan = Added F-W", (max(0, yt - 10), yt + int(0.16 * bh), max(0, hcx - int(0.095 * bh)), min(ws_r, hcx + int(0.095 * bh))), (320, 320)),
    ]
    for idx_r, (title, box, sz) in enumerate(specs_rows):
        if idx_r < 3:
            imgs = [
                (fw_p_r, "1. F-W Ref Photo"),
                (fw_n_r, "2. F-W Ref Normal"),
                (fw_sn, "3. Stage 1 Sculpt Normal"),
                (fw_clay, "4. Stage 1 Sculpt Clay"),
                (fw_contrib, "5. Cyan = Added F-W"),
                (evis_fw, "6. F-W Error (Mag=Spill,Blu=Miss)"),
            ]
        else:
            imgs = [
                (fw_p_r, "1. F-W Ref Photo"),
                (ob_sn, "2. +35deg Sculpt Normal"),
                (ob_clay, "3. +35deg Sculpt Clay"),
                (ob_contrib, "4. +35deg Cyan = Added F-W"),
                (fw_clay, "5. +12deg Sculpt Clay"),
                (fw_contrib, "6. +12deg Cyan = Added F-W"),
            ]
        row = np.hstack([_tile(im, box, lb, sz) for im, lb in imgs])
        # Pad width to match widest row (6 * 360 = 2160)
        target_w_row = 6 * 320
        if row.shape[1] != target_w_row:
            row = cv2.resize(row, (target_w_row, int(round(row.shape[0] * target_w_row / row.shape[1]))), interpolation=cv2.INTER_AREA)
        hdr = np.full((28, target_w_row, 3), (18, 22, 26), dtype=np.uint8)
        cv2.putText(hdr, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 235, 190), 1, cv2.LINE_AA)
        rows_out.append(np.vstack([hdr, row]))

    out_sheet = art / "stage1_fw_overview_and_zooms.png"
    Image.fromarray(np.vstack(rows_out)).save(out_sheet)
    print(f"\nSaved visual proof sheet: {out_sheet} (total elapsed {time.perf_counter()-t_all:.1f}s)")


if __name__ == "__main__":
    main()
