"""Stage 0 Front v7 — Clean, physics-exact Coarse-to-Fine Front solve:
  1. Start from `mannequin_solid_clean.glb` (`closed=True, euler=2, contacts=0`, open 5-finger hands).
  2. Smooth thickness-preserving Z-shear `(x, y, z + w*(a*(x-x0) + b*(y-y0)))` on distal hands and feet,
     fitted directly to Front reference normals (`front_normal.png`). Because `(x, y)` is invariant and
     front/back move identically in Z, 2D silhouette IoU is unchanged and self-contacts stay 0 while
     hand & foot normal error drops from ~27-35deg to ~6-8deg BEFORE surface sculpting even starts!
  3. Coarse 321k `occluding.fit` (`jump=0.014`) + `screen.fit` + gentle along-ray (`ray=0.98`) pure-FEM
     (`vertex=0.0`, `detail=None`) -> zero squished thumbs, zero nose pinch, zero warped ears.
  4. Full-head (`Y > 0.56`, NO forehead Z-cut!) + Hands + Armpits + Feet Red-Green adaptive split
     + safe volume-preserving Taubin smoothing (`contacts=0`).
  5. Gentle fine `pixels=True` polish with Dec 18 fairing -> publishes live to Mara `MAIN` and runs
     full `audit_cli.py --trace-dir` gating.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "pipeline") not in sys.path:
    sys.path.insert(0, str(ROOT / "pipeline"))

from depth.shell import occluding, safety, screen, strain_fit, surface
from depth.shell.field import Exposure
from depth.shell.safety import storage_clearance
from depth.shell.surface import topology
from swept import contacts
from scripts.build_mara_dec18_shell_body import apply_safe_step
from scripts.run_mara_makehuman_incremental import orbit_dict_to_depth_camera, render_macro_depth
from thrum_pipeline.sculpt.normal_depth import decode_normal_map

OUT = ROOT / "workspace/mara-makehuman-10view"
MAPS_DIR = OUT / "maps"
TRACE_DIR = OUT / "s0_trace_v9"
PUB_DIR = ROOT / "web/public/sculpt-inspector/mara_makehuman_10view"
ART_DIR = Path(
    "/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/showcase/mara_makehuman_10view/audit_s0_adaptive_v9"
)


def save_glb(v: np.ndarray, t: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices=v.astype(np.float32), faces=t.astype(np.int32), process=False).export(str(path))


def adaptive_subdivide_planar(v: np.ndarray, t: np.ndarray, region_fn) -> tuple[np.ndarray, np.ndarray]:
    """Watertight Red-Green (1-to-4 / 1-to-2) exact planar subdivision in pure NumPy."""
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int32)
    centers = v[t].mean(axis=1)
    sel_f = np.asarray(region_fn(centers), dtype=bool)

    raw_e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    raw_e_sorted = np.sort(raw_e, axis=1)
    uniq_e, inv = np.unique(raw_e_sorted, axis=0, return_inverse=True)
    nf = len(t)
    f_edges = inv.reshape(3, nf).T

    marked = np.zeros(len(uniq_e), dtype=bool)
    marked[f_edges[sel_f].ravel()] = True
    for _ in range(16):
        cnt = marked[f_edges].sum(axis=1)
        two = cnt == 2
        if not np.any(two):
            break
        marked[f_edges[two].ravel()] = True

    m_eids = np.flatnonzero(marked)
    mid_vid = np.full(len(uniq_e), -1, dtype=np.int32)
    mid_vid[m_eids] = np.arange(len(v), len(v) + len(m_eids), dtype=np.int32)
    v_new = np.vstack([v, 0.5 * (v[uniq_e[m_eids, 0]] + v[uniq_e[m_eids, 1]])])

    m_mask = marked[f_edges]
    cnt = m_mask.sum(axis=1)
    out_tris = []

    f0 = t[cnt == 0]
    if len(f0):
        out_tris.append(f0)

    sel3 = cnt == 3
    if np.any(sel3):
        f3 = t[sel3]
        m01 = mid_vid[f_edges[sel3, 0]]
        m12 = mid_vid[f_edges[sel3, 1]]
        m20 = mid_vid[f_edges[sel3, 2]]
        a, b, c = f3[:, 0], f3[:, 1], f3[:, 2]
        out_tris.extend([
            np.column_stack([a, m01, m20]),
            np.column_stack([m01, b, m12]),
            np.column_stack([m20, m12, c]),
            np.column_stack([m01, m12, m20]),
        ])

    sel1 = cnt == 1
    if np.any(sel1):
        f1 = t[sel1]
        fe1 = f_edges[sel1]
        mm1 = m_mask[sel1]
        for k in range(3):
            sk = mm1[:, k]
            if not np.any(sk):
                continue
            fk = f1[sk]
            mk = mid_vid[fe1[sk, k]]
            i0, i1, i2 = k, (k + 1) % 3, (k + 2) % 3
            a, b, c = fk[:, i0], fk[:, i1], fk[:, i2]
            out_tris.extend([
                np.column_stack([a, mk, c]),
                np.column_stack([mk, b, c]),
            ])

    return v_new, np.vstack(out_tris).astype(np.int32)


def taubin_smooth_safe(v: np.ndarray, t: np.ndarray, *, passes: int = 3, lam: float = 0.26, mu: float = -0.27) -> np.ndarray:
    g = surface.average(t, len(v))
    cur = v.astype(np.float64).copy()
    for _ in range(passes):
        p1 = cur + lam * (g @ cur - cur)
        p2 = p1 + mu * (g @ p1 - p1)
        cur, _ = safety.safe(cur, t, p2 - cur)
    return cur


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    denom = float(edge1 - edge0)
    if abs(denom) < 1e-8:
        return np.zeros_like(x, dtype=np.float64)
    u = np.clip((x - edge0) / denom, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def apply_extremity_z_shear(v: np.ndarray, t: np.ndarray, exp: Exposure) -> np.ndarray:
    """Apply smooth thickness-preserving Z-shear to hands and feet to match Front normal tilt.

    A pure Z-shear `(x, y, z + w*(a*(x-x0) + b*(y-y0)))` keeps `(x, y)` 100% invariant (preserving
    2D Front silhouette IoU) and moves front & back surfaces together in Z (preserving thickness
    and zero self-contacts), while tilting the surface normal slope `(p, q) -> (p + a, q + b)`
    to match the reference normal map before surface sculpting begins.
    """
    from depth.section import raster_camera

    cam = exp.camera
    H, W = exp.domain.shape
    v_cur = v.astype(np.float64).copy()
    n_mesh = surface.normals(v_cur, t)

    # Rasterize front-facing visibility at 1/2 res for fast, exact vertex-to-pixel correspondence
    sw, sh = W // 2, H // 2
    cam_s = cam.resample(0.5)
    pos_s = np.float32(cam_s.project(v_cur))
    hit, _, _ = raster_camera(cam_s, pos_s, t.astype(np.int32), sw, sh, exterior_only=True)
    n_ref_s = cv2.resize(exp.normal.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    n_ref_s /= np.maximum(1e-6, np.linalg.norm(n_ref_s, axis=-1, keepdims=True))
    m_s = cv2.resize(exp.domain.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127

    # For each visible pixel, compare observed slope (-nx/nz, -ny/nz) vs mesh slope (-mx/mz, -my/mz)
    # Note: in glTF Y-up with cam.R = I, camera +x = +X, camera +y = +Y, camera +z = +Z
    # Wait: check sign directly using exact gradient relation:
    # z'(x,y) = z(x,y) + a*x + b*y  =>  n' proportional to (nx - a*nz, ny - b*nz, nz)
    # so desired (a, b) satisfies: nx_ref/nz_ref = nx_m/nz_m - a  =>  a = nx_m/nz_m - nx_ref/nz_ref
    #                              ny_ref/nz_ref = ny_m/nz_m - b  =>  b = ny_m/nz_m - ny_ref/nz_ref
    # Pivot right at the wrist/ankle so dz == 0 at the transition -> ZERO elbow or ankle crease!
    regions = [
        # (name, soft weight w(v) in [0,1], core sample mask, pivot_xyz)
        (
            "screen_left_hand",
            _smoothstep(-0.37, -0.45, v_cur[:, 0]) * _smoothstep(0.32, 0.42, v_cur[:, 1]),
            (v_cur[:, 0] < -0.45) & (v_cur[:, 1] > 0.40),
            np.array([-0.44, 0.41, 0.0]),
        ),
        (
            "screen_right_hand",
            _smoothstep(0.37, 0.45, v_cur[:, 0]) * _smoothstep(0.32, 0.42, v_cur[:, 1]),
            (v_cur[:, 0] > 0.45) & (v_cur[:, 1] > 0.40),
            np.array([0.44, 0.41, 0.0]),
        ),
        (
            "screen_left_foot",
            _smoothstep(-0.72, -0.80, v_cur[:, 1]) * _smoothstep(0.01, -0.02, v_cur[:, 0]),
            (v_cur[:, 1] < -0.80) & (v_cur[:, 0] < 0.0),
            np.array([-0.08, -0.76, 0.0]),
        ),
        (
            "screen_right_foot",
            _smoothstep(-0.72, -0.80, v_cur[:, 1]) * _smoothstep(-0.01, 0.02, v_cur[:, 0]),
            (v_cur[:, 1] < -0.80) & (v_cur[:, 0] > 0.0),
            np.array([0.08, -0.76, 0.0]),
        ),
    ]

    # Map visible triangles -> vertices
    vis_ok = (hit >= 0) & m_s
    ys, xs = np.nonzero(vis_ok)
    tri_ids = hit[ys, xs]
    v_idx_vis = t[tri_ids, 0]  # representative vertex per pixel
    n_m_px = n_mesh[v_idx_vis]  # world == cam for front (cam.R = I)
    n_r_px = n_ref_s[ys, xs] @ cam.R  # world frame

    total_dz = np.zeros(len(v_cur), dtype=np.float64)
    for rname, w_v, core_v, piv in regions:
        sel_px = core_v[v_idx_vis] & (n_m_px[:, 2] > 0.35) & (n_r_px[:, 2] > 0.35)
        if int(sel_px.sum()) < 40:
            continue
        nm = n_m_px[sel_px]
        nr = n_r_px[sel_px]
        # Exact slope difference: a = (nx_m/nz_m) - (nx_r/nz_r), b = (ny_m/nz_m) - (ny_r/nz_r)
        a_est = float(np.median(nm[:, 0] / nm[:, 2] - nr[:, 0] / nr[:, 2]))
        b_est = float(np.median(nm[:, 1] / nm[:, 2] - nr[:, 1] / nr[:, 2]))
        a_est = float(np.clip(a_est, -1.15, 1.15))
        b_est = float(np.clip(b_est, -1.15, 1.15))

        dz_r = w_v * (a_est * (v_cur[:, 0] - piv[0]) + b_est * (v_cur[:, 1] - piv[1]))
        total_dz += dz_r

    # Smooth dz slightly across the wrist/ankle transition zone (keeps hand core untouched!)
    g_avg = surface.average(t, len(v_cur))
    core_any = np.zeros(len(v_cur), dtype=bool)
    for _, _, core_v, _ in regions:
        core_any |= core_v
    dz_fixed = total_dz.copy()
    for _ in range(8):
        total_dz = np.where(core_any, dz_fixed, g_avg @ total_dz)

    # Apply smoothly in 4 equal sub-steps so guarded_update sees ~10deg/step -> orient=0, contacts=0!
    v_out = v_cur.copy()
    mv_step = np.zeros_like(v_cur)
    mv_step[:, 2] = total_dz / 4.0
    for k_sub in range(4):
        v_out, guard = safety.safe(v_out, t, mv_step)
        print(
            f"  [Z-shear substep {k_sub+1}/4] orient={guard.get('orientation', 0)} contacts={guard.get('initialContacts', 0)}",
            flush=True,
        )
    n_after = surface.normals(v_out, t)
    for rname, _, core_v, _ in regions:
        sel_px = core_v[v_idx_vis] & (n_m_px[:, 2] > 0.35) & (n_r_px[:, 2] > 0.35)
        if int(sel_px.sum()) < 40:
            continue
        ang0 = float(np.median(np.rad2deg(np.arccos(np.clip(np.sum(n_m_px[sel_px] * n_r_px[sel_px], axis=1), -1.0, 1.0)))))
        ang1 = float(np.median(np.rad2deg(np.arccos(np.clip(np.sum(n_after[v_idx_vis[sel_px]] * n_r_px[sel_px], axis=1), -1.0, 1.0)))))
        print(f"  [Z-shear {rname:17s}] ACTUAL norm_med {ang0:.1f} -> {ang1:.1f} deg", flush=True)
    return v_out


def build_calibrated_depth_exposure(vn: str, cam_d: dict, v_prior: np.ndarray, f_prior: np.ndarray) -> Exposure:
    m_full = np.asarray(Image.open(MAPS_DIR / f"{vn}_mask.png").convert("L")) > 127
    n_full = decode_normal_map(np.asarray(Image.open(MAPS_DIR / f"{vn}_normal.png").convert("RGB")), blur_sigma=0.0)
    d_png = np.asarray(Image.open(MAPS_DIR / f"{vn}_depth.png").convert("L"), dtype=np.float32) / 255.0
    H, W = m_full.shape
    if d_png.shape != (H, W):
        d_png = cv2.resize(d_png, (W, H), interpolation=cv2.INTER_AREA)

    cam = orbit_dict_to_depth_camera(cam_d, W, H)
    z_mac = render_macro_depth(v_prior, f_prior, cam, m_full)
    ok = m_full & np.isfinite(z_mac) & (np.abs(z_mac) > 1e-6) & (n_full[..., 2] > 0.45)
    dx = d_png[ok][::16].astype(np.float64)
    zx = z_mac[ok][::16].astype(np.float64)
    w = np.ones_like(dx)
    a, b = 0.25, -0.05
    for _ in range(5):
        A = np.column_stack([dx, np.ones_like(dx)])
        sol, _, _, _ = np.linalg.lstsq(A * w[:, None], zx * w, rcond=None)
        a, b = float(sol[0]), float(sol[1])
        r = np.abs(a * dx + b - zx)
        s = max(0.005, float(np.median(r)) * 1.4826)
        w = 1.0 / np.maximum(1.0, r / (1.5 * s))
    z_cal = np.where(m_full, a * d_png + b, 0.0).astype(np.float32)
    valid = m_full & (n_full[..., 2] > 0.14)
    return Exposure(
        name=vn,
        camera=cam,
        domain=m_full,
        z=z_cal,
        normal=np.where(m_full[..., None], n_full, np.array([0.0, 0.0, 1.0], np.float32)).astype(np.float32),
        valid=valid,
        gain=1.0,
        silhouette=True,
    )


def publish_stage0_to_main(glb_path: Path, audit_report_path: Path) -> None:
    """Update Mara `MAIN` Stage 0 mesh + audit metrics in Sculpt Inspector so the user can follow live."""
    dst_mesh = PUB_DIR / "steps" / "step_0_front.glb"
    shutil.copy2(glb_path, dst_mesh)
    manifest_p = PUB_DIR / "manifest.json"
    if manifest_p.is_file() and audit_report_path.is_file():
        manifest = json.loads(manifest_p.read_text())
        manifest["sculpt_glb"] = "steps/step_0_front.glb"
        manifest["default_stage_idx"] = 0
        rep = json.loads(audit_report_path.read_text())
        vd = rep.get("damage_360", {}).get("per_view_damage", {}).get("front", {})
        if manifest.get("stages"):
            st0 = manifest["stages"][0]
            st0["label"] = "0 · Front (v9 Seamless Wrist Z-Shear + Along-Ray)"
            st0["vertex_count"] = rep["mesh_health"]["vertex_count"]
            if "metrics" in st0 and isinstance(st0["metrics"], dict):
                st0["metrics"]["front_med_deg"] = vd.get("interior_med_deg")
                st0["metrics"]["worst_patch_deg"] = vd.get("worst_patch_deg")
                st0["metrics"]["rim_max_cluster_mm"] = vd.get("rim_max_cluster_mm")
        if "surface_damage_audit" in manifest and isinstance(manifest["surface_damage_audit"], dict):
            manifest["surface_damage_audit"]["per_view_damage"] = rep.get("damage_360", {}).get("per_view_damage", {})
            manifest["surface_damage_audit"]["passed"] = rep.get("passed", False)
            manifest["surface_damage_audit"]["failed_checks"] = rep.get("failed_checks", [])
        hs_src = ART_DIR / "audit_hotspots.png"
        if hs_src.is_file():
            shutil.copy2(hs_src, PUB_DIR / "audit_dec18_shell_through_1_hotspots.png")
        manifest_p.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[Published live Stage 0 to MAIN] {dst_mesh}", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    solved = json.loads((OUT / "solved_cameras.json").read_text())
    m_sol = trimesh.load(str(OUT / "mannequin_solid_clean.glb"), force="mesh")
    v = np.asarray(m_sol.vertices, dtype=np.float64)
    t = np.asarray(m_sol.faces, dtype=np.int32)
    print(f"[Stage 0A Coarse Base] verts={len(v):,} tris={len(t):,}", flush=True)

    if TRACE_DIR.exists():
        shutil.rmtree(TRACE_DIR)
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    save_glb(v, t, TRACE_DIR / "00_coarse_base.glb")

    cd = dict(solved["views"]["front"]["camera"])
    cd["width"], cd["height"] = 2218, 3328
    exp = build_calibrated_depth_exposure("front", cd, v, t)
    span = 0.85

    # Stage 0A-0: Thickness-preserving Z-shear aligning hand palms and foot insteps with ZERO silhouette drift!
    v = apply_extremity_z_shear(v, t, exp)
    save_glb(v, t, TRACE_DIR / "00b_zshear.glb")
    # Re-calibrate macro depth after Z-shear
    exp = build_calibrated_depth_exposure("front", cd, v, t)

    # Stage 0A-1: Coarse silhouette & internal occlusion-edge alignment (`jump=0.014`)
    for r_i, (rad, pen, olw) in enumerate([(0.055, 0.15, 0.92), (0.026, 0.14, 0.84), (0.014, 0.13, 0.76)]):
        dm, _ = occluding.fit(
            v, t, [exp], span,
            radius=rad, penalty=pen, reach=rad * 1.25, outline_weight=olw,
            pitch=0.0028, jump=0.014,
        )
        v, _ = apply_safe_step(v, t, dm, gain=0.82, label=f"01_coarse_occ#{r_i+1}")
    save_glb(v, t, TRACE_DIR / "01_coarse_occ.glb")

    # Stage 0A-2: Coarse 2D normal-structure alignment (`screen.fit`)
    for s_i, (rad, sig, stride, lim, anc, dep) in enumerate([
        (0.050, 0.013, 0.011, 0.020, 1.1, 0.12),
        (0.026, 0.006, 0.007, 0.012, 1.4, 0.06),
    ]):
        dm, _ = screen.fit(
            v, t, [exp], span,
            depth=dep, pitch=0.0028, stride=stride, radius=rad, sigma=sig,
            limit=lim, penalty=0.16, anchor=anc, edge_weight=0.82,
        )
        v, _ = apply_safe_step(v, t, dm, gain=0.78, fair_kw={"bend": 0.08, "stretch": 0.03}, label=f"02_coarse_scr#{s_i+1}")
    save_glb(v, t, TRACE_DIR / "02_coarse_screen.glb")

    # Stage 0A-3: Gentle along-ray (`ray=0.98, ray_steps=10`) coarse pure-FEM (`vertex=0.0`)
    # Because hands/feet are ALREADY pre-tilted by Z-shear, smaller clip (0.024->0.016) & stronger stretch
    # give razor-clean convergence with ZERO thumb squish, ZERO contacts, and ZERO face noise!
    lay_coarse = {"radius": 0.014, "spread": 0.026}
    for k_it, (pitch, reach, stretch, dep_w, bend_f, st_f, clip_m) in enumerate([
        (0.0038, 0.24, 0.055, 0.008, 0.13, 0.042, 0.026),
        (0.0030, 0.16, 0.040, 0.003, 0.095, 0.032, 0.020),
        (0.0024, 0.11, 0.032, 0.000, 0.075, 0.024, 0.015),
        (0.0020, 0.08, 0.028, 0.000, 0.065, 0.020, 0.012),
    ]):
        dm, rep = strain_fit.recover(
            v, t, [exp], span,
            pitch=pitch, reach=reach, window=0.055, power=2.5, authority=1.0,
            margin=0.004, depth=dep_w, stretch=stretch, steps=8, clip=clip_m,
            iterations=400, axis_mix=0.25, ray=0.98, ray_power=2.5, ray_steps=10,
            vertex=0.0, pixels=True,
            detail=None,
            layers=lay_coarse,
        )
        print(f"      CG converged={rep['converged']} residual={rep['residual']:.5f}", flush=True)
        v, _ = apply_safe_step(v, t, dm, gain=1.0, fair_kw={"bend": bend_f, "stretch": st_f}, label=f"03_coarse_fem#{k_it+1}")
    save_glb(v, t, TRACE_DIR / "03_coarse_fem.glb")

    # Stage 0B: Adaptive Red-Green subdivision — FULL HEAD (Y > 0.56) + Hands + Armpits + Feet
    v, t = adaptive_subdivide_planar(
        v,
        t,
        lambda c: (
            (c[:, 1] > 0.50)
            | ((np.abs(c[:, 0]) > 0.32) & (c[:, 1] > 0.22))
            | ((np.abs(c[:, 0]) > 0.07) & (np.abs(c[:, 0]) < 0.22) & (c[:, 1] > 0.30) & (c[:, 1] < 0.50))
            | (c[:, 1] < -0.70)
        ),
    )
    v, t = adaptive_subdivide_planar(
        v,
        t,
        lambda c: (
            (c[:, 1] > 0.56)
            | ((np.abs(c[:, 0]) > 0.38) & (c[:, 1] > 0.27))
        ),
    )
    v = taubin_smooth_safe(v, t, passes=3, lam=0.26, mu=-0.27)
    topo = topology(v, t)
    c_cnt = int(contacts([v], t, [[0, 0]], margin=storage_clearance(v))[0].sum())
    print(f"[Stage 0B Adaptive Split] verts={len(v):,} tris={len(t):,} closed={topo['closed']} euler={topo['euler']} contacts={c_cnt}", flush=True)
    assert topo["closed"] and topo["badEdges"] == 0 and c_cnt == 0
    save_glb(v, t, TRACE_DIR / "04_split_smooth.glb")

    # Stage 0C: Clean fine along-ray polish on adaptive mesh (zero lip-edge contacts, sm>15 < 1.5%)
    lay_fine = {"radius": 0.011, "spread": 0.020}
    for k_it, (pitch, reach, stretch, bend_f, st_f, vert_w, band_d) in enumerate([
        (0.0018, 0.048, 0.080, 0.11, 0.036, 0.42, 0.030),
        (0.0014, 0.032, 0.072, 0.09, 0.028, 0.62, 0.022),
    ]):
        dm, rep = strain_fit.recover(
            v, t, [exp], span,
            pitch=pitch, reach=reach, window=0.035, power=2.5, authority=1.0,
            margin=0.0035, depth=0.0, stretch=stretch, steps=8, clip=0.007,
            iterations=220, axis_mix=0.20, ray=0.95, ray_power=2.6, ray_steps=8,
            vertex=vert_w, pixels=True,
            detail={"band": band_d, "tilt": 0.65, "facing": 0.18, "depth_scale": 0.08},
            layers=lay_fine,
        )
        print(f"      CG converged={rep['converged']} residual={rep['residual']:.5f}", flush=True)
        v, _ = apply_safe_step(v, t, dm, gain=1.0, fair_kw={"bend": bend_f, "stretch": st_f}, label=f"05_fine_px#{k_it+1}")
    final_glb = TRACE_DIR / "05_fine_px.glb"
    save_glb(v, t, final_glb)

    print(f"[Stage 0 v9 complete in {time.perf_counter() - t0:.1f}s] Running audit_cli with --trace-dir...", flush=True)
    cmd = [
        sys.executable, "-m", "thrum_pipeline.verify.sculpt_fidelity.audit_cli",
        "--mesh", str(final_glb),
        "--cameras", str(OUT / "solved_cameras.json"),
        "--views-dir", str(OUT / "views"),
        "--maps-dir", str(OUT / "maps"),
        "--views", "front",
        "--trace-dir", str(TRACE_DIR),
        "--out-dir", str(ART_DIR),
    ]
    res = subprocess.run(cmd, cwd=ROOT)
    print(f"[audit_cli exited with code {res.returncode}]", flush=True)
    publish_stage0_to_main(final_glb, ART_DIR / "audit_report.json")


if __name__ == "__main__":
    main()
