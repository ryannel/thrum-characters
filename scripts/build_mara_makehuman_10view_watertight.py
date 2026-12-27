"""Build Mara's 10-view MakeHuman watertight Front-locked native (2218x3328) sculpt.

Uses the repository's Dec 18 watertight pipeline (`pipeline/sculpt/hull.py`, `fit.py`,
`opposite.py`, `sequence.py`, `paired.py`):
  1. Multi-view signed-distance visual hull across all 10 rigid-calibrated MakeHuman views
     (`rank=1, protect=('front', 'back')`), forgiving 1-view arm-pose drift while protecting
     the Front and Back silhouettes, yielding ONE seamless watertight 3D manifold.
  2. Orientation-preserving visible-ray moment refinement (`fit.refine`) across all 10 views'
     normals and depths (`guarded_step`, zero inverted triangles, zero sheet seams).
  3. Native 1:1 (2218x3328) smooth-crease Stage 0 Front lock (`Sequence(..., rim=True)`),
     lightly depth-anchored to the 10-view fitted watertight hull so arms & feet match the
     true 3D turnaround pose without ski-feet or double-arm ghosts.
  4. Watertight closure (`paired.close`) fusing Stage 0 Front + 10-view fitted hull + antipodal
     native 2218x3328 Back (`opposite.antipode`), verifying:
       - `topology['closed'] == True` (watertight manifold, zero seams),
       - `changed == 0` at BOTH 1x and 2x subpixel on Stage 0 Front (bit-exact Front lock!).
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "pipeline") not in sys.path:
    sys.path.insert(0, str(ROOT / "pipeline"))

from depth.camera import Camera
from depth.rays import View
from depth.section import raster_camera
from depth.shell.surface import topology
from sculpt import fit, hull, opposite, paired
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
WT_DIR = OUT / "watertight_10view"
PUB_DIR = ROOT / "web/public/sculpt-inspector/mara_makehuman_10view_watertight"
ART_DIR = Path(
    "/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/showcase/mara_makehuman_10view_watertight"
)

VIEW_SPECS = [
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


def render_mesh_depth_macro(v_gltf: np.ndarray, faces: np.ndarray, cam_depth: Camera, target_mask: np.ndarray) -> np.ndarray:
    H, W = target_mask.shape
    sw, sh = max(256, W // 3), max(256, H // 3)
    cam_s = Camera(
        cam_depth.R,
        cam_depth.scale * (sw / float(W)),
        np.array(
            [
                cam_depth.offset[0] * (sw / float(W)),
                cam_depth.offset[1] * (sh / float(H)),
                cam_depth.offset[2],
            ],
            dtype=np.float64,
        ),
    )
    hit, _, z_s = raster_camera(cam_s, cam_s.project(v_gltf), faces.astype(np.int32), sw, sh)
    valid = hit >= 0
    if not np.any(valid):
        return np.zeros((H, W), dtype=np.float64)
    _, nn = distance_transform_edt(~valid, return_indices=True)
    z_fill = z_s[nn[0], nn[1]].astype(np.float32)
    z_sm = cv2.GaussianBlur(z_fill, (0, 0), sigmaX=5.0)
    return cv2.resize(z_sm, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float64)


def solve_clean_heightfield(
    n_cam: np.ndarray,
    mask: np.ndarray,
    px_per_m: float,
    z_macro: np.ndarray,
    *,
    lam_body: float = 1.0e-6,
    lam_feet: float = 2.0e-5,
) -> np.ndarray:
    """Native smooth-crease Poisson heightfield with exact world-centered metric anchor."""
    H, W = mask.shape
    step_m = 1.0 / float(px_per_m)
    n_f = n_cam.astype(np.float64)
    n_f /= np.maximum(1e-6, np.linalg.norm(n_f, axis=-1, keepdims=True))
    nz = np.maximum(0.14, n_f[..., 2])
    p_m = np.clip(-n_f[..., 0] / nz, -7.0, 7.0) * step_m
    q_m = np.clip(n_f[..., 1] / nz, -7.0, 7.0) * step_m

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
    # Only relax hard occlusion creases (> 0.36) so face/hands/knees stay razor-sharp
    w_data = np.where(gn_all > 0.36, np.maximum(0.20, 1.0 / (1.0 + ((gn_all - 0.36) / 0.24) ** 2)), 1.0)
    w_smooth = 0.08 * (np.clip((gn_all - 0.36) / 0.30, 0.0, 1.0) ** 2)

    bh = max(1.0, float(ys.max() - ys.min()))
    yf = (ys - ys.min()) / bh
    lam = np.where(yf > 0.91, lam_feet, lam_body)
    A = (G.T @ (sparse.diags(w_data + w_smooth, format="csr") @ G)) + sparse.diags(lam, format="csr")
    b = (G.T @ (w_data * g_all)) + lam * z_macro[ys, xs]
    z_sol = spsolve(A.tocsc(), b)
    z_img = np.zeros((H, W), dtype=np.float32)
    z_img[ys, xs] = z_sol.astype(np.float32)
    return z_img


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


def render_inspection_sheets(manifest: dict, glb_path: Path, pub_dir: Path, art_dir: Path) -> None:
    scene = trimesh.load(str(glb_path), force="mesh")
    v_bl = gnm_yup_to_blender_zup_np(np.asarray(scene.vertices, dtype=np.float64))
    f_all = np.asarray(scene.faces, dtype=np.int32)
    vn_bl = compute_vertex_normals(v_bl, f_all)

    # 1. 10-view overview
    rw, rh, tw, th = 554, 832, 260, 390
    view_rows = []
    for v in manifest["views"]:
        vn = v["view_name"]
        ph = cv2.resize(np.asarray(Image.open(pub_dir / v["channels"]["photo"]).convert("RGB")), (rw, rh), interpolation=cv2.INTER_AREA)
        nr = cv2.resize(np.asarray(Image.open(pub_dir / v["channels"]["normal"]).convert("RGB")), (rw, rh), interpolation=cv2.INTER_AREA)
        cl, sn = render_clay_and_normal(v_bl, f_all, vn_bl, v["camera"], rw, rh)
        view_rows.append(
            np.concatenate(
                [
                    label_tile(cv2.resize(ph, (tw, th)), f"{vn} | Ref Photo"),
                    label_tile(cv2.resize(nr, (tw, th)), f"{vn} | Ref Normal"),
                    label_tile(cv2.resize(sn, (tw, th)), f"{vn} | Sculpt Normal"),
                    label_tile(cv2.resize(cl, (tw, th)), f"{vn} | Sculpt Clay"),
                ],
                axis=1,
            )
        )
    left_c = np.concatenate(view_rows[:5], axis=0)
    right_c = np.concatenate(view_rows[5:], axis=0)
    div = np.full((left_c.shape[0], 10, 3), 42, dtype=np.uint8)
    Image.fromarray(np.concatenate([left_c, div, right_c], axis=1)).save(art_dir / "overview_10view_clay_and_normals.png")

    # 2. High-res zoomed anatomical crops
    zw, zh = 1109, 1664
    zoom_specs = [
        ("front", "Front Face", (0.37, 0.04, 0.63, 0.21)),
        ("front", "Front Left Hand", (0.76, 0.16, 0.99, 0.36)),
        ("front", "Front Right Hand", (0.01, 0.16, 0.24, 0.36)),
        ("front", "Front Bust/Armpits/Elbows", (0.18, 0.20, 0.82, 0.45)),
        ("west", "West (+90) Head & Ribcage", (0.22, 0.05, 0.78, 0.52)),
        ("east", "East (-90) Head & Ribcage", (0.22, 0.05, 0.78, 0.52)),
        ("back", "Back (180) Deltoids/Arms/Spine", (0.14, 0.14, 0.86, 0.54)),
        ("back", "Back (180) Glutes/Thighs", (0.25, 0.42, 0.75, 0.76)),
    ]
    vmap = {v["view_name"]: v for v in manifest["views"]}
    hi_cache = {}
    z_rows = []
    for vn, title, (x0, y0, x1, y1) in zoom_specs:
        if vn not in hi_cache:
            v = vmap[vn]
            ph = cv2.resize(np.asarray(Image.open(pub_dir / v["channels"]["photo"]).convert("RGB")), (zw, zh), interpolation=cv2.INTER_AREA)
            nr = cv2.resize(np.asarray(Image.open(pub_dir / v["channels"]["normal"]).convert("RGB")), (zw, zh), interpolation=cv2.INTER_AREA)
            cl, sn = render_clay_and_normal(v_bl, f_all, vn_bl, v["camera"], zw, zh)
            hi_cache[vn] = (ph, nr, sn, cl)
        ph, nr, sn, cl = hi_cache[vn]
        def cb(im):
            return cv2.resize(im[int(y0 * zh) : int(y1 * zh), int(x0 * zw) : int(x1 * zw)], (320, 320), interpolation=cv2.INTER_AREA)
        z_rows.append(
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
    Image.fromarray(np.concatenate(z_rows, axis=0)).save(art_dir / "zooms_anatomical_regions.png")

    # 3. Unfamiliar obliques
    base_cam = dict(vmap["front"]["camera"])
    unfamiliar = [
        ("Oblique +22° / +12°", 22.0, 12.0),
        ("Oblique -22° / -10°", -22.0, -10.0),
        ("Oblique +68° / +14°", 68.0, 14.0),
        ("Oblique -68° / +14°", -68.0, 14.0),
        ("Oblique +156° / +10°", 156.0, 10.0),
        ("Oblique -156° / -10°", -156.0, -10.0),
    ]
    ob_rows = []
    for i in range(0, len(unfamiliar), 2):
        pts = []
        for lbl, az, el in unfamiliar[i : i + 2]:
            cd = dict(base_cam)
            cd["azimuth_deg"] = az
            cd["elevation_deg"] = el
            cl, sn = render_clay_and_normal(v_bl, f_all, vn_bl, cd, 480, 720)
            pts.append(label_tile(cv2.resize(cl, (340, 510)), f"{lbl} | Sculpt Clay"))
            pts.append(label_tile(cv2.resize(sn, (340, 510)), f"{lbl} | Sculpt Normal"))
        ob_rows.append(np.concatenate(pts, axis=1))
    Image.fromarray(np.concatenate(ob_rows, axis=0)).save(art_dir / "unfamiliar_obliques_clay.png")


def main() -> None:
    t0 = time.perf_counter()
    WT_DIR.mkdir(parents=True, exist_ok=True)
    PUB_DIR.mkdir(parents=True, exist_ok=True)
    (PUB_DIR / "refs").mkdir(exist_ok=True)
    (PUB_DIR / "steps").mkdir(exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    solved = json.loads((OUT / "solved_cameras.json").read_text())
    al = solved["mannequin_align"]
    m_mesh = trimesh.load(str(OUT / "mannequin_makehuman.glb"), force="mesh")
    v_bl_al = gnm_yup_to_blender_zup_np(np.asarray(m_mesh.vertices, dtype=np.float64)) * float(al["scale"]) + np.array(
        [float(al["dx_m"]), 0.0, float(al["dz_m"])], dtype=np.float64
    )
    v_al_gltf = np.column_stack([v_bl_al[:, 0], v_bl_al[:, 2], -v_bl_al[:, 1]]).astype(np.float64)
    f_al = np.asarray(m_mesh.faces, dtype=np.int32)

    # Copy clean refs
    for vn, _ in VIEW_SPECS:
        shutil.copy2(VIEWS_DIR / f"{vn}.png", PUB_DIR / f"refs/{vn}_photo.png")
        shutil.copy2(MAPS_DIR / f"{vn}_mask.png", PUB_DIR / f"refs/{vn}_mask.png")
        shutil.copy2(MAPS_DIR / f"{vn}_normal.png", PUB_DIR / f"refs/{vn}_normal.png")
        shutil.copy2(MAPS_DIR / f"{vn}_depth.png", PUB_DIR / f"refs/{vn}_depth.png")

    # 1) Build working 10-view `View` objects at 1/3 res (740x1110) for fast 10-view watertight hull + moment refine
    work_w, work_h = 740, 1110
    views_work = []
    for vn, _ in VIEW_SPECS:
        cam_d = dict(solved["views"][vn]["camera"])
        cam_w = orbit_dict_to_depth_camera(cam_d, work_w, work_h)
        m_full = np.asarray(Image.open(MAPS_DIR / f"{vn}_mask.png").convert("L")) > 127
        n_full = decode_normal_map(np.asarray(Image.open(MAPS_DIR / f"{vn}_normal.png").convert("RGB")), blur_sigma=0.2)
        m_w = cv2.resize(m_full.astype(np.uint8) * 255, (work_w, work_h), interpolation=cv2.INTER_NEAREST) > 127
        n_w = cv2.resize(n_full.astype(np.float32), (work_w, work_h), interpolation=cv2.INTER_AREA)
        n_w /= np.maximum(1e-6, np.linalg.norm(n_w, axis=-1, keepdims=True))
        z_mac_w = render_mesh_depth_macro(v_al_gltf, f_al, cam_w, m_w)
        z_w = solve_clean_heightfield(n_w, m_w, cam_w.scale, z_mac_w, lam_body=3.0e-6, lam_feet=4.0e-5)
        valid_w = m_w & (n_w[..., 2] > 0.25)
        views_work.append(View(vn, cam_w, z_w.astype(np.float32), valid_w, n_w.astype(np.float32), foreground=m_w))

    print(f"[1/4] Building 10-view watertight visual hull (rank=1, protect=front/back, step=5mm)...", flush=True)
    t_h = time.perf_counter()
    # Bounding box centered around 0 in glTF Y-up: X in [-0.72, 0.72], Y in [-1.02, 1.02], Z in [-0.48, 0.48]
    step_m = 0.0055
    axes, field = hull.sample_grid(views_work, bounds=(0.72, 1.02, 0.48), step=step_m, rank=1, protect=("front", "back"))
    hull_mesh, hull_info = hull.extract(axes, field, step_m, smooth=2, min_voxels=30)
    print(f"      Extracted watertight hull: {len(hull_mesh.xyz):,} verts, {len(hull_mesh.faces):,} tris, topo={topology(hull_mesh.xyz, hull_mesh.faces)} in {time.perf_counter()-t_h:.1f}s", flush=True)

    print(f"[2/4] Refining 10-view watertight hull with all 10 views (fit.refine, 6 iters)...", flush=True)
    t_r = time.perf_counter()
    cal_views, offsets = fit.register_ranges(hull_mesh, views_work)
    refined_hull, ref_info = fit.refine(hull_mesh, cal_views, step=step_m, iterations=6, depth=True, slopes=2.0, width=4.0)
    print(f"      Refined 10-view hull in {time.perf_counter()-t_r:.1f}s | last_rms={ref_info['moves'][-1]['rms']*1000:.2f}mm backtracks={[m['backtracks'] for m in ref_info['moves']]}", flush=True)
    export_surface_glb(refined_hull, PUB_DIR / "steps/step_1_10view_hull_fit.glb")

    # 3) Native 1:1 (2218x3328) Stage 0 Front Lock anchored lightly to the 10-view refined hull!
    print(f"[3/4] Stamping native 1:1 (2218x3328) Stage 0 Front lock (rim=True)...", flush=True)
    t_f = time.perf_counter()
    m_front = np.asarray(Image.open(MAPS_DIR / "front_mask.png").convert("L")) > 127
    n_front = decode_normal_map(np.asarray(Image.open(MAPS_DIR / "front_normal.png").convert("RGB")), blur_sigma=0.0)
    H, W = m_front.shape
    cam_f_d = dict(solved["views"]["front"]["camera"])
    cam_f_d["width"], cam_f_d["height"] = W, H
    cam_f_raw = orbit_dict_to_depth_camera(cam_f_d, W, H)
    # Anchor Front's macro Z directly to the 10-view refined watertight hull (NOT mannequin!) so arms/feet match 100%!
    z_f_mac = render_mesh_depth_macro(refined_hull.xyz, refined_hull.faces, cam_f_raw, m_front)
    z_front = solve_clean_heightfield(n_front, m_front, cam_f_raw.scale, z_f_mac, lam_body=1.2e-6, lam_feet=1.5e-5)
    m_f_clean = m_front.copy()
    m_f_clean[0, :] = m_f_clean[-1, :] = m_f_clean[:, 0] = m_f_clean[:, -1] = False
    fv = front_camera(
        View(
            "front",
            cam_f_raw,
            np.where(m_f_clean, z_front, 0.0).astype(np.float32),
            m_f_clean,
            np.where(m_f_clean[..., None], n_front, np.array([0.0, 0.0, 1.0], np.float32)).astype(np.float32),
            foreground=m_f_clean,
        )
    )
    front_seq = Sequence(fv, span=0.65, subpixel=True, rim=True)
    front_surf = front_seq.surface
    export_surface_glb(front_surf, PUB_DIR / "steps/step_0_front_lock.glb")
    print(f"      Stage 0 Front locked: {len(front_surf.xyz):,} verts, {len(front_surf.faces):,} tris in {time.perf_counter()-t_f:.1f}s", flush=True)

    # 4) Align native 2218x3328 Back antipodally & run paired.close() -> Watertight + BIT-EXACT Front Lock!
    print(f"[4/4] Aligning native 2218x3328 Back (antipode) & welding watertight closure (paired.close)...", flush=True)
    t_c = time.perf_counter()
    m_back = np.asarray(Image.open(MAPS_DIR / "back_mask.png").convert("L")) > 127
    n_back = decode_normal_map(np.asarray(Image.open(MAPS_DIR / "back_normal.png").convert("RGB")), blur_sigma=0.0)
    cam_b_d = dict(solved["views"]["back"]["camera"])
    cam_b_d["width"], cam_b_d["height"] = W, H
    cam_b_raw = orbit_dict_to_depth_camera(cam_b_d, W, H)
    z_b_mac = render_mesh_depth_macro(refined_hull.xyz, refined_hull.faces, cam_b_raw, m_back)
    z_back = solve_clean_heightfield(n_back, m_back, cam_b_raw.scale, z_b_mac, lam_body=1.2e-6, lam_feet=1.5e-5)
    m_b_clean = m_back.copy()
    m_b_clean[0, :] = m_b_clean[-1, :] = m_b_clean[:, 0] = m_b_clean[:, -1] = False
    bv_raw = View(
        "back",
        cam_b_raw,
        np.where(m_b_clean, z_back, 0.0).astype(np.float32),
        m_b_clean,
        np.where(m_b_clean[..., None], n_back, np.array([0.0, 0.0, 1.0], np.float32)).astype(np.float32),
        foreground=m_b_clean,
    )
    cam_b_anti, anti_stats = opposite.antipode(fv, bv_raw)
    bv_anti = replace(bv_raw, camera=cam_b_anti)
    print(f"      Back antipode aligned: accepted={anti_stats['accepted']} after_med={anti_stats['after']['median']*1000:.2f}mm", flush=True)

    final_surf, close_stats = paired.close(front_surf, fv.camera, m_f_clean, refined_hull, rear=bv_anti)
    topo_final = topology(final_surf.xyz, final_surf.faces)
    print(
        f"      CLOSED WATERTIGHT: {len(final_surf.xyz):,} verts, {len(final_surf.faces):,} tris | "
        f"closed={topo_final['closed']} euler={topo_final['euler']} | "
        f"front@1 changed={close_stats['rays']['1']['changed']} front@2 changed={close_stats['rays']['2']['changed']} "
        f"in {time.perf_counter()-t_c:.1f}s",
        flush=True,
    )
    assert topo_final["closed"], f"Expected watertight closed mesh, got {topo_final}"
    assert close_stats["rays"]["1"]["changed"] == 0 and close_stats["rays"]["2"]["changed"] == 0
    final_glb = PUB_DIR / "steps/step_2_watertight_front_locked.glb"
    export_surface_glb(final_surf, final_glb)

    # Write manifest & register in Sculpt Inspector
    manifest_views = []
    for i, (vn, nice_lbl) in enumerate(VIEW_SPECS):
        cd = dict(solved["views"][vn]["camera"])
        cd["width"], cd["height"] = W, H
        manifest_views.append(
            {
                "view_name": vn,
                "label": f"{nice_lbl} ({cd['azimuth_deg']:+.0f}°/{cd['elevation_deg']:+.0f}°)",
                "view_kind": "primary" if i == 0 else "lock",
                "holdout": False,
                "camera": cd,
                "channels": {
                    "photo": f"refs/{vn}_photo.png",
                    "mask": f"refs/{vn}_mask.png",
                    "normal": f"refs/{vn}_normal.png",
                    "normal_source": "lotus_normal_d_4k_tight_face_hand",
                    "depth": f"refs/{vn}_depth.png",
                    "depth_source": "smooth_crease_poisson_2218",
                },
                "diagnostics": {"iou": solved["views"][vn]["stats"]["iou"]},
            }
        )

    manifest = {
        "subject_id": "mara_makehuman_10view_watertight",
        "character_id": "mara",
        "title": "Mara — 10-View Watertight Front-Locked Native (2218×3328)",
        "scope": "whole_body",
        "sculpt_glb": "steps/step_2_watertight_front_locked.glb",
        "default_stage_idx": 2,
        "lock_audit": {
            "mode": "sequential_perspective_lock",
            "lock_preserved": True,
            "front_normal_drift_deg": 0.0,
            "front_1x_changed": 0,
            "front_2x_changed": 0,
            "watertight_closed": True,
        },
        "views": manifest_views,
        "stages": [
            {
                "key": "stage_0_front",
                "label": "0. Front 1:1 Native Lock (2218×3328)",
                "focus_view": "front",
                "glb": "steps/step_0_front_lock.glb",
            },
            {
                "key": "stage_1_hull_fit",
                "label": "1. 10-View Watertight Hull + Multi-View Fit",
                "focus_view": "west",
                "glb": "steps/step_1_10view_hull_fit.glb",
            },
            {
                "key": "stage_2_final_watertight",
                "label": "2. Final Watertight 10-View Sculpt (Front Locked 1:1)",
                "focus_view": "front",
                "glb": "steps/step_2_watertight_front_locked.glb",
            },
        ],
    }

    # Run independent full 10-view 360° surface audit on BOTH Stage 1 (hull+fit) and Stage 2 (final watertight)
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
        final_glb,
        audit_views,
        work_res=960,
        out_hotspot_sheet_path=ART_DIR / "audit_watertight_hotspots.png",
    )
    shutil.copy2(ART_DIR / "audit_watertight_hotspots.png", PUB_DIR / "audit_watertight_hotspots.png")
    manifest["surface_damage_360"] = rep
    manifest["hotspot_sheet"] = "audit_watertight_hotspots.png"
    (PUB_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (WT_DIR / "final_360_audit.json").write_text(json.dumps(rep, indent=2) + "\n")

    # Register in Sculpt Inspector index.json
    idx_path = ROOT / "web/public/sculpt-inspector/index.json"
    idx_data = json.loads(idx_path.read_text())
    for ch in idx_data.get("characters", []):
        if ch.get("id") == "mara":
            exps = [e for e in ch.get("experiments", []) if e.get("subject_id") != "mara_makehuman_10view_watertight"]
            exps.insert(
                0,
                {
                    "subject_id": "mara_makehuman_10view_watertight",
                    "label": "Full Body — 10-View Watertight Front-Locked (2218×3328)",
                    "scope": "whole_body",
                    "manifest": "mara_makehuman_10view_watertight/manifest.json",
                },
            )
            ch["experiments"] = exps
    idx_path.write_text(json.dumps(idx_data, indent=2) + "\n")

    print("\n=== WATERTIGHT 10-VIEW 360° AUDIT SUMMARY ===")
    print("passed:", rep["passed"])
    for vn, vd in rep["per_view_damage"].items():
        print(
            f"  {vn:10s}: med={vd['interior_med_deg']:5.2f}deg p95={vd['interior_p95_deg']:5.2f}deg "
            f"worst_patch={vd['worst_patch_deg']:5.2f}deg gouge={vd['gouge_px_pct']:4.2f}% "
            f"rim_run={vd['rim_max_cluster_mm']:4.1f}mm webbed={vd['webbed_pocket_count']} flagged={vd['flagged']}"
        )

    print("Rendering labeled inspection sheets...", flush=True)
    render_inspection_sheets(manifest, final_glb, PUB_DIR, ART_DIR)
    print(f"DONE watertight 10-view build, audit & sheets in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
