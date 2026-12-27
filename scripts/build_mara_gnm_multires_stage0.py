"""Build Mara's Stage 0 (Front) full-body sculpt on pure-quad Catmull-Clark GNM Body v4.

Pure-quad Catmull-Clark `L0 -> L1 -> L2` (`507,970` verts, `0.95 mm` head / `1.1 mm` hand
spacing, ZERO marching-cubes voxels) with:
  00_base_l0      : Clean open-palm GNM pure-quad skin (`mannequin_pose_fitted.glb`),
                    elbow/armpit/inframammary crease relaxation, forearm-ramped ray-depth
                    palm alignment, and rigid ankle-pitch foot alignment (zero sole fold!)
  01_inplane_l0   : Joint orthographic silhouette SDF + 512px-calibrated GLR facial anchors
                    with ear-shape preservation
  02_sculpt_l0    : L0 sparse normal-offset macro solve (1.0 exterior freedom up to lip/nostril
                    edges, wide smooth forearm/ankle/ear camera-ray transitions -> zero cuffs!)
  03_sculpt_l1    : Catmull-Clark L1 (`127k` verts) meso relief solve
  04_sculpt_l2    : Catmull-Clark L2 (`508k` verts) crisp fine-feature solve + flush rigid
                    `EyeLeft` & `EyeRight` globes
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
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_mara_makehuman_guides import build_makehuman_pose_rotvecs
from thrum_pipeline.gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, GNMBodyAdapter
from thrum_pipeline.sculpt.lbs_torch import DifferentiableGNMBody
from thrum_pipeline.sculpt.normal_depth import decode_normal_map
from thrum_pipeline.sculpt.people_locks import (
    auto_orient_normal_map,
    blender_zup_to_gnm_yup_np,
    compute_people_freedom_mask,
    enforce_eyeball_clearance,
    gnm_yup_to_blender_zup_np,
    rigid_reattach_interior_parts,
)
from thrum_pipeline.sculpt.ray_lock_solver import _build_glr_to_body_index_map
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    LevelOptions,
    ViewSensor,
    align_front_silhouette_in_plane,
    catmull_clark_limit,
    catmull_clark_operator,
    compute_vertex_normals,
    edge_incidence,
    feather_protection_mask,
    follow_frozen_cavities,
    quads_to_triangles,
    run_progressive_multires_sculpt,
    smooth_ramp,
    unit_vectors,
)
from thrum_pipeline.verify.likeness.metrics import detect_glr_landmarks

WS = ROOT / "workspace/mara-makehuman-10view"
VIEWS_DIR = WS / "views"
MAPS_DIR = WS / "maps"
PUB_DIR = ROOT / "web/public/sculpt-inspector/mara_makehuman_10view"


def load_full_gnm_reference_pose(adapter: GNMBodyAdapter, skin_vidx: np.ndarray, skin_bl: np.ndarray) -> np.ndarray:
    """Build a 37,105-vert GNM reference array whose skin matches `skin_bl`, with interior eyes/teeth aligned."""
    gnm_fit = np.load(ROOT / "workspace/m0d-gnm-prediction/mara_gnm_fit.npz")
    body = DifferentiableGNMBody(device="cpu")
    v_rest, j_rest = body.evaluate_neutral(torch.tensor(gnm_fit["body_identity"], dtype=torch.float32))
    rv = build_makehuman_pose_rotvecs(tuple(adapter.control_joint_names))
    with torch.no_grad():
        v_full_ref = body.pose_lbs(v_rest, j_rest, rv).detach().cpu().numpy().astype(np.float64)
    v_full_cur = v_full_ref.copy()
    v_full_cur[skin_vidx] = blender_zup_to_gnm_yup_np(skin_bl)
    return rigid_reattach_interior_parts(adapter, v_full_ref, v_full_cur)


def _seat_eyeballs_flush(
    adapter: GNMBodyAdapter,
    full_ref_yup: np.ndarray,
    skin_vidx: np.ndarray,
    skin_l0_bl: np.ndarray,
    forward_offset_m: float = 0.0014,
) -> np.ndarray:
    """Rigidly reattach eyeballs to sculpted L0 orbital anchors and seat them snug behind eyelids."""
    v_full_cur = full_ref_yup.copy()
    v_full_cur[skin_vidx] = blender_zup_to_gnm_yup_np(skin_l0_bl)
    v_full_cur = rigid_reattach_interior_parts(adapter, full_ref_yup, v_full_cur)
    # Seat eyeballs slightly forward (+Z in Y-up) so zero dark hollow socket moat shows around the rim!
    for eye_key in ("left_eye", "right_eye"):
        if eye_key in adapter.vertex_groups:
            em = adapter.vertex_groups[eye_key] > 0.5
            v_full_cur[em, 2] += float(forward_offset_m)
    return v_full_cur


def export_clay_glb(
    verts_bl: np.ndarray,
    quads: np.ndarray,
    out_path: Path,
    *,
    adapter: GNMBodyAdapter | None = None,
    v_full_eyes_yup: np.ndarray | None = None,
    include_eyes: bool = True,
    limit: bool = False,
) -> Path:
    v_bl = catmull_clark_limit(verts_bl, quads) if limit else verts_bl
    v_yup = blender_zup_to_gnm_yup_np(v_bl).astype(np.float32)
    tris = quads_to_triangles(quads).astype(np.int32)
    mat_skin = trimesh.visual.material.PBRMaterial(
        name="ClaySkin",
        baseColorFactor=[194, 190, 184, 255],
        metallicFactor=0.0,
        roughnessFactor=0.58,
    )
    mesh = trimesh.Trimesh(vertices=v_yup, faces=tris, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(material=mat_skin)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="Body", geom_name="Body")

    if include_eyes and adapter is not None and v_full_eyes_yup is not None:
        parts = adapter.split_parts(vertices_override=v_full_eyes_yup)
        mat_eye = trimesh.visual.material.PBRMaterial(
            name="ClayEye",
            baseColorFactor=[200, 197, 192, 255],
            metallicFactor=0.0,
            roughnessFactor=0.45,
        )
        for pname in ("EyeLeft", "EyeRight"):
            if pname not in parts or len(parts[pname].quads) == 0:
                continue
            pm = parts[pname]
            em = trimesh.Trimesh(vertices=pm.vertices.astype(np.float32), faces=quads_to_triangles(pm.quads), process=False)
            em.visual = trimesh.visual.TextureVisuals(material=mat_eye)
            scene.add_geometry(em, node_name=pname, geom_name=pname)

    scene.export(str(out_path), file_type="glb")
    return out_path


def relax_lbs_joint_creases(
    v_bl: np.ndarray,
    q0: np.ndarray,
    adapter: GNMBodyAdapter,
    skin_vidx: np.ndarray,
) -> np.ndarray:
    """Volume-preserving Taubin smooth localized strictly to bent-elbow, raised-armpit, and deep bust folds."""
    v = v_bl.copy()
    a, b, D_e = edge_incidence(q0, len(v))
    A_e = (D_e.T @ D_e).tocsr()
    deg = np.maximum(1.0, A_e.diagonal().astype(np.float64))

    # 1. Elbow-crook crease (`_arm` x `_elbow/_forearm`) — strong bend needs 36 Taubin iterations
    u_ids = [i for i, jn in enumerate(adapter.deform_joint_names) if jn.endswith("_arm")]
    e_ids = [i for i, jn in enumerate(adapter.deform_joint_names) if "_elbow" in jn or "_forearm" in jn]
    w_elb = np.zeros(len(v), dtype=np.float64)
    if u_ids and e_ids:
        wu = adapter.deform_weights_88[skin_vidx][:, u_ids].sum(axis=1).astype(np.float64)
        we = adapter.deform_weights_88[skin_vidx][:, e_ids].sum(axis=1).astype(np.float64)
        w_elb = smooth_ramp(0.03, 0.20, 4.0 * wu * we)

    # 2. Armpit crease (`spine`/`shoulder` x `_arm`)
    s_ids = [i for i, jn in enumerate(adapter.deform_joint_names) if ("spine" in jn or "shoulder" in jn)]
    w_ax = np.zeros(len(v), dtype=np.float64)
    if s_ids and u_ids:
        ws = adapter.deform_weights_88[skin_vidx][:, s_ids].sum(axis=1).astype(np.float64)
        wu = adapter.deform_weights_88[skin_vidx][:, u_ids].sum(axis=1).astype(np.float64)
        w_ax = smooth_ramp(0.04, 0.22, 4.0 * ws * wu)

    # 3. Sharp inframammary crease fold on front chest (torso z_frac 0.63..0.73, |x|<0.16, sharp edge_cos < 0.72)
    vn = compute_vertex_normals(v, q0)
    ecos = np.einsum("ij,ij->i", vn[a], vn[b])
    v_sharp = np.zeros(len(v), dtype=np.float64)
    np.maximum.at(v_sharp, a, smooth_ramp(0.82, 0.45, ecos))
    np.maximum.at(v_sharp, b, smooth_ramp(0.82, 0.45, ecos))
    z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
    zf = (v[:, 2] - z_min) / max(0.3, z_max - z_min)
    y_mid = float(np.median(v[:, 1]))
    bust_band = (zf >= 0.62) & (zf <= 0.75) & (np.abs(v[:, 0]) < 0.17) & (v[:, 1] < y_mid)
    w_bust = feather_protection_mask(v_sharp * bust_band.astype(np.float64), q0, rings=2, decay=0.70)

    w_tot = np.clip(np.maximum.reduce([w_elb, 0.95 * w_ax, 0.65 * w_bust]), 0.0, 1.0)
    for _ in range(36):
        v = v - (0.45 * w_tot)[:, None] * ((A_e @ v) / deg[:, None])
        v = v + (0.47 * w_tot)[:, None] * ((A_e @ v) / deg[:, None])
    return v


def align_palms_along_camera_ray(
    v_bl: np.ndarray,
    q0: np.ndarray,
    groups: dict[str, np.ndarray],
    cam: CameraModel,
    mask: np.ndarray,
    n_ref_cam: np.ndarray,
) -> np.ndarray:
    """Tilt open palms cleanly onto `front_normal.png` strictly along the camera ray (Blender Y)."""
    v = v_bl.copy()
    h, w = mask.shape
    dist_in = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    vn_cam = unit_vectors(cam.world_normals_to_cam(compute_vertex_normals(v, q0)))
    uv, _ = cam.project(v)

    for side, xr in (("right", (0, int(0.24 * w))), ("left", (int(0.76 * w), w))):
        fa = groups[f"{side}_forearm"] > 0.2
        hd = groups[f"{side}_hand"] > 0.2
        fa_pts = v[fa]
        hd_pts = v[hd]
        c_hd = hd_pts.mean(axis=0)
        d_to_hd = np.linalg.norm(fa_pts - c_hd, axis=1)
        p_wrist = fa_pts[d_to_hd < np.percentile(d_to_hd, 12)].mean(axis=0)
        p_elbow = fa_pts[d_to_hd > np.percentile(d_to_hd, 88)].mean(axis=0)
        axis_fa = p_wrist - p_elbow
        L = float(np.linalg.norm(axis_fa))
        u = axis_fa / max(1e-6, L)

        sub = np.zeros_like(mask)
        sub[int(0.16 * h):int(0.35 * h), xr[0]:xr[1]] = True
        cy, cx = np.unravel_index(np.argmax(np.where(sub, dist_in, 0.0)), dist_in.shape)
        r_px = max(8, int(round(0.015 * w)))
        patch = (np.hypot(np.arange(h)[:, None] - cy, np.arange(w)[None, :] - cx) <= r_px) & mask
        n_obs = n_ref_cam[patch].mean(axis=0)
        n_obs /= max(1e-6, float(np.linalg.norm(n_obs)))

        v_sel = hd & (np.hypot(uv[:, 0] - cx, uv[:, 1] - cy) <= r_px * 1.3) & (vn_cam[:, 2] > 0.30)
        if int(v_sel.sum()) < 10:
            continue
        n_cur = vn_cam[v_sel].mean(axis=0)
        n_cur /= max(1e-6, float(np.linalg.norm(n_cur)))

        dkx = float(np.clip(n_obs[0] / max(0.35, n_obs[2]) - n_cur[0] / max(0.35, n_cur[2]), -1.15, 1.15))
        dkz = float(np.clip(n_obs[1] / max(0.35, n_obs[2]) - n_cur[1] / max(0.35, n_cur[2]), -0.45, 0.45))

        sel = fa | hd
        rel_e = v[sel] - p_elbow[None, :]
        t = (rel_e @ u) / max(1e-6, L)
        w_r = smooth_ramp(0.20, 0.95, t)
        rel_w = v[sel] - p_wrist[None, :]
        dy_shift = np.clip(dkx * rel_w[:, 0] + dkz * rel_w[:, 2], -0.045, 0.045) * w_r
        v[sel, 1] += dy_shift
        print(
            f"[Palm Ray-Align] {side:5s} hand: obs={np.round(n_obs, 3)} cur={np.round(n_cur, 3)} "
            f"-> dkx={dkx:+.3f}, dkz={dkz:+.3f} (max |dy|={np.max(np.abs(dy_shift))*1000:.1f}mm)",
            flush=True,
        )
    return v


def align_feet_by_ankle_pitch(
    v_bl: np.ndarray,
    q0: np.ndarray,
    cam: CameraModel,
    mask: np.ndarray,
    n_ref_cam: np.ndarray,
) -> np.ndarray:
    """Rigidly pitch feet smoothly around the ankle X-axis to match Front instep slope WITHOUT sole folding."""
    z_min, z_max = float(v_bl[:, 2].min()), float(v_bl[:, 2].max())
    bh = max(0.3, z_max - z_min)
    zf = (v_bl[:, 2] - z_min) / bh
    ankle_band = (zf >= 0.048) & (zf <= 0.072)
    z_ank = float(np.median(v_bl[ankle_band, 2]))
    y_ank = float(np.median(v_bl[ankle_band, 1]))
    w_f = smooth_ramp(0.088, 0.036, zf)

    h, w = mask.shape
    foot_sel_base = zf < 0.048

    def _pitch(deg: float) -> np.ndarray:
        v = v_bl.copy()
        ang = np.deg2rad(deg) * w_f
        c, s = np.cos(ang), np.sin(ang)
        dy = v[:, 1] - y_ank
        dz = v[:, 2] - z_ank
        # Right-hand rotation around +X: y' = c*y - s*z, z' = s*y + c*z
        v[:, 1] = y_ank + c * dy - s * dz
        v[:, 2] = z_ank + s * dy + c * dz
        return v

    best_deg = 0.0
    best_err = 1e9
    for deg in np.linspace(-18.0, 8.0, 27):
        vt = _pitch(float(deg))
        vn_cam = unit_vectors(cam.world_normals_to_cam(compute_vertex_normals(vt, q0)))
        uv, _ = cam.project(vt)
        ui = np.clip(np.rint(uv[:, 0]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(uv[:, 1]).astype(np.int32), 0, h - 1)
        sel = foot_sel_base & (vn_cam[:, 2] > 0.20) & mask[vi, ui]
        if int(sel.sum()) < 20:
            continue
        ang_err = np.degrees(np.arccos(np.clip(np.sum(vn_cam[sel] * n_ref_cam[vi[sel], ui[sel]], axis=-1), -1.0, 1.0)))
        # Keep mild regularization so toes stay natural in side profile
        score = float(np.median(ang_err)) + 0.08 * abs(float(deg))
        if score < best_err:
            best_err = score
            best_deg = float(deg)

    v_out = _pitch(best_deg)
    print(f"[Foot Ankle-Pitch] optimal pitch={best_deg:+.1f}deg (instep normal score={best_err:.2f}deg)", flush=True)
    return v_out


def detect_front_head_glr_anchors(
    adapter: GNMBodyAdapter,
    full_to_skin: np.ndarray,
    groups: dict[str, np.ndarray],
    rgb_full: np.ndarray,
    mask_full: np.ndarray,
    work_w: int,
    work_h: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Detect high-confidence GLR facial/ear landmarks on a 512px-normalized Front head crop."""
    glr_slots, body_lidx = _build_glr_to_body_index_map(adapter, "vit_large")
    skin_lidx = full_to_skin[body_lidx]
    valid = skin_lidx >= 0
    glr_slots = glr_slots[valid]
    skin_lidx = skin_lidx[valid]

    ys_f, xs_f = np.nonzero(mask_full)
    if len(xs_f) < 200:
        return []
    fy0, fy1 = int(ys_f.min()), int(ys_f.max())
    fx0, fx1 = int(xs_f.min()), int(xs_f.max())
    fbh = max(1, fy1 - fy0)
    fcx = 0.5 * (fx0 + fx1)
    cy0 = max(0, int(round(fy0 - 0.03 * fbh)))
    cy1 = min(rgb_full.shape[0], int(round(fy0 + 0.21 * fbh)))
    hw_c = int(round(0.135 * fbh))
    cx0 = max(0, int(round(fcx - hw_c)))
    cx1 = min(rgb_full.shape[1], int(round(fcx + hw_c)))
    head_crop = rgb_full[cy0:cy1, cx0:cx1]
    ch, cw = head_crop.shape[:2]

    det_scale = 512.0 / float(max(ch, cw))
    dw, dh = max(64, int(round(cw * det_scale))), max(64, int(round(ch * det_scale)))
    head_512 = cv2.resize(head_crop, (dw, dh), interpolation=cv2.INTER_AREA)

    coords, sigmas, _ = detect_glr_landmarks(head_512, preset="vit_large")
    if coords is None:
        print("[WARN] GLR landmark detection returned None on Front head crop", flush=True)
        return []

    sx_full_to_work = float(work_w) / float(rgb_full.shape[1])
    sy_full_to_work = float(work_h) / float(rgb_full.shape[0])
    c_mapped = coords[glr_slots].astype(np.float64)
    c_mapped[:, 0] = (c_mapped[:, 0] / det_scale + cx0) * sx_full_to_work
    c_mapped[:, 1] = (c_mapped[:, 1] / det_scale + cy0) * sy_full_to_work
    sig_512 = sigmas[glr_slots].astype(np.float64)

    forehead_g = groups.get("forehead_region", np.zeros(len(groups["skin"]), dtype=np.float64))
    is_uncertain = (sig_512 > 5.5) | (forehead_g[skin_lidx] > 0.5)
    w_clean = np.where(
        is_uncertain,
        0.0,
        np.clip(2.0 / np.maximum(sig_512, 1.2), 0.12, 0.85),
    )
    n_good = int((w_clean > 0.05).sum())
    print(
        f"[GLR] Detected {n_good}/{len(skin_lidx)} confident facial/ear anchors "
        f"(crop={cw}x{ch} -> {dw}x{dh}, sigma_p50={float(np.median(sig_512)):.2f}px)",
        flush=True,
    )
    return [(skin_lidx, c_mapped, w_clean)]


def build_wide_appendage_ray_mask(
    v_bl: np.ndarray,
    q0: np.ndarray,
    groups: dict[str, np.ndarray],
) -> np.ndarray:
    """Build a wide, ultra-smooth `[0, 1]` camera-ray blend mask for hands, ears, and feet.

    Ramps smoothly across 15-20 cm of forearm, 10 cm of shin, and 6 rings around the ear root
    so there is ZERO wrist cuff, ZERO ankle step, and ZERO ear-root seam!
    """
    n = len(v_bl)
    w_arm_hand = np.zeros(n, dtype=np.float64)
    for side in ("left", "right"):
        fa = groups[f"{side}_forearm"] > 0.15
        hd = groups[f"{side}_hand"] > 0.15
        fa_pts = v_bl[fa]
        c_hd = v_bl[hd].mean(axis=0)
        d_to_hd = np.linalg.norm(fa_pts - c_hd, axis=1)
        p_wrist = fa_pts[d_to_hd < np.percentile(d_to_hd, 12)].mean(axis=0)
        p_elbow = fa_pts[d_to_hd > np.percentile(d_to_hd, 88)].mean(axis=0)
        axis_fa = p_wrist - p_elbow
        L = max(1e-4, float(np.linalg.norm(axis_fa)))
        u = axis_fa / L
        sel = fa | hd
        t = ((v_bl[sel] - p_elbow[None, :]) @ u) / L
        # Wide smooth ramp from mid-forearm (t=0.25) all the way to wrist (t=0.95) -> ZERO wrist cuff!
        w_arm_hand[sel] = np.maximum(w_arm_hand[sel], smooth_ramp(0.25, 0.95, t))

    z_min, z_max = float(v_bl[:, 2].min()), float(v_bl[:, 2].max())
    zf = (v_bl[:, 2] - z_min) / max(0.3, z_max - z_min)
    w_foot = smooth_ramp(0.11, 0.035, zf)

    w_ear = feather_protection_mask(groups.get("ears", np.zeros(n)), q0, rings=6, decay=0.82)
    return np.clip(np.maximum.reduce([w_arm_hand, w_foot, w_ear]), 0.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Mara Stage 0 (Front) via pure-quad Catmull-Clark GNM multires.")
    ap.add_argument("--work-res", type=int, default=1800, help="Long-edge sensor resolution for Front maps")
    ap.add_argument("--levels", type=int, default=2, help="Catmull-Clark multires levels (2 = 508k verts)")
    ap.add_argument("--trace-dir", type=Path, default=WS / "s0_gnm_v6", help="Sub-step output folder")
    ap.add_argument("--publish", action="store_true", help="Publish final GLB to MAIN steps/step_0_front.glb")
    ap.add_argument("--limit-surface", action="store_true", help="Apply exact Catmull-Clark limit surface on export")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.trace_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load GNM Body v4 pure-quad SKIN topology + clean open-palm pose prior (`mannequin_pose_fitted.glb`)
    adapter = GNMBodyAdapter(DEFAULT_GNM_BODY_NPZ)
    skin_mask = adapter.vertex_groups["skin"] > 0.5
    skin_vidx = np.flatnonzero(skin_mask).astype(np.int32)
    full_to_skin = np.full(adapter.num_vertices, -1, dtype=np.int32)
    full_to_skin[skin_vidx] = np.arange(len(skin_vidx), dtype=np.int32)
    q_keep = np.all(skin_mask[adapter.quads], axis=1)
    q0 = full_to_skin[adapter.quads[q_keep]].astype(np.int32)
    groups = {k: np.asarray(v[skin_vidx], dtype=np.float64) for k, v in adapter.vertex_groups.items()}

    m_base = trimesh.load(str(WS / "mannequin_pose_fitted.glb"), force="mesh")
    v0_raw = gnm_yup_to_blender_zup_np(np.asarray(m_base.vertices, dtype=np.float64))
    v0_bl = relax_lbs_joint_creases(v0_raw, q0, adapter, skin_vidx)
    full_ref_yup = load_full_gnm_reference_pose(adapter, skin_vidx, v0_bl)

    # 2. Load calibrated Front camera + native high-res reference photo, mask, and normals
    solved = json.loads((WS / "solved_cameras.json").read_text())
    cam_d = dict(solved["views"]["front"]["camera"])
    if "target_blender_m" not in cam_d and "target_gltf_m" in cam_d:
        tg = cam_d["target_gltf_m"]
        cam_d["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]

    rgb_full = np.asarray(Image.open(VIEWS_DIR / "front.png").convert("RGB"), dtype=np.uint8)
    mask_full = np.asarray(Image.open(MAPS_DIR / "front_mask.png").convert("L"), dtype=np.uint8) > 127
    n_rgb_full = np.asarray(Image.open(MAPS_DIR / "front_normal.png").convert("RGB"), dtype=np.uint8)

    nh, nw = n_rgb_full.shape[:2]
    sc = float(args.work_res) / float(max(nh, nw))
    w = int(round(nw * sc))
    h = int(round(nh * sc))
    mask_w = cv2.resize(mask_full.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    n_rgb_w = cv2.resize(n_rgb_full, (w, h), interpolation=cv2.INTER_AREA)
    cam_w = CameraModel.from_orbit_dict(cam_d, width=w, height=h)

    n_dec = decode_normal_map(n_rgb_w, blur_sigma=0.35)
    n_cam, signs, sign_sc = auto_orient_normal_map(n_dec, v0_bl, q0, cam_w, mask_w)
    print(f"[Front Sensor] {w}x{h} (ortho_scale={cam_w.ortho_scale_m:.4f}m) | normal_signs={signs} (score={sign_sc:.3f})", flush=True)

    # Smooth ray-aligned palm tilt + rigid ankle-pitch foot alignment (zero sole folding!)
    v0_bl = align_palms_along_camera_ray(v0_bl, q0, groups, cam_w, mask_w, n_cam)
    v0_bl = align_feet_by_ankle_pitch(v0_bl, q0, cam_w, mask_w, n_cam)
    v_eyes_0 = _seat_eyeballs_flush(adapter, full_ref_yup, skin_vidx, v0_bl)
    export_clay_glb(v0_bl, q0, args.trace_dir / "00_base_l0.glb", adapter=adapter, v_full_eyes_yup=v_eyes_0)

    front_sensor = ViewSensor(
        "front",
        cam_w,
        mask_w,
        normal_cam=n_cam,
        depth_near=None,
        view_weight=1.4,
        normal_weight=1.0,
        contour_weight=1.0,
        depth_weight=0.0,
        z_tol_m=0.0055,
    )
    m0 = front_sensor.evaluate_quick_metrics(v0_bl, q0)
    print(f"[00_base_l0]     metrics={m0}", flush=True)

    # 3. Detect 512px-normalized GLR facial anchors + build clean cavity & freedom masks
    inplane_anchors = detect_front_head_glr_anchors(adapter, full_to_skin, groups, rgb_full, mask_full, w, h)

    freedom_base = compute_people_freedom_mask(v0_bl, groups, scope="whole_body")
    mouth_sock = np.clip(groups.get("mouth_sock", np.zeros(len(v0_bl))), 0.0, 1.0)
    skin_ext = np.clip(groups.get("skin_exterior", np.ones(len(v0_bl))), 0.0, 1.0)
    observe_mask = np.clip(skin_ext * (1.0 - mouth_sock), 0.0, 1.0)
    cavity_mask = ((mouth_sock > 0.5) | (skin_ext < 0.5)).astype(np.float64)

    # Damp ears strongly (0.82) during in-plane alignment so helix tips never stretch into elf-ear points!
    hand_m = np.maximum(groups.get("left_hand", np.zeros(len(v0_bl))), groups.get("right_hand", np.zeros(len(v0_bl))))
    ear_m = groups.get("ears", np.zeros(len(v0_bl)))
    ip_freedom = (
        freedom_base
        * (1.0 - 0.35 * smooth_ramp(0.35, 0.90, hand_m))
        * (1.0 - 0.82 * smooth_ramp(0.20, 0.75, ear_m))
    )

    # 4. Substep 01: Orthographic in-plane (right, up) silhouette + GLR facial landmark alignment
    t1 = time.monotonic()
    v_aligned = align_front_silhouette_in_plane(
        v0_bl,
        q0,
        front_sensor,
        freedom=ip_freedom,
        inplane_anchors=inplane_anchors,
        cavity_mask=(cavity_mask > 0.5),
        steps=16,
        max_shift_m=0.030,
    )
    v_aligned = follow_frozen_cavities(v0_bl, v_aligned, q0, cavity_mask > 0.5)
    v_aligned = align_palms_along_camera_ray(v_aligned, q0, groups, cam_w, mask_w, n_cam)
    front_sensor.clear_cache()
    m1 = front_sensor.evaluate_quick_metrics(v_aligned, q0)
    print(f"[01_inplane_l0]  metrics={m1} ({time.monotonic() - t1:.1f}s)", flush=True)
    v_eyes_1 = _seat_eyeballs_flush(adapter, full_ref_yup, skin_vidx, v_aligned)
    export_clay_glb(v_aligned, q0, args.trace_dir / "01_inplane_l0.glb", adapter=adapter, v_full_eyes_yup=v_eyes_1)

    # 5. Substeps 02..04: Progressive Catmull-Clark L0 -> L1 -> L2 Front Normal Stamping
    # Keep ALL exterior vertices (`cavity_mask <= 0.5`) at FULL freedom = 1.0 (zero pin wall on lip/nostril rim!)
    # and feather ONLY the observation data weight (`sculpt_obs`) smoothly into the interior cavities!
    guard_obs = feather_protection_mask(cavity_mask, q0, rings=3, decay=0.72)
    sculpt_free = np.where(cavity_mask > 0.5, 0.0, 1.0).astype(np.float64)
    sculpt_obs = np.clip(observe_mask * (1.0 - 0.90 * guard_obs), 0.0, 1.0)

    # Wide, ultra-smooth camera-ray blend mask across forearm->hand, shin->foot, and ear root -> ZERO wrist cuffs!
    ray_blend_l0 = build_wide_appendage_ray_mask(v_aligned, q0, groups)

    level_opts = {
        0: LevelOptions(
            steps=10,
            carrier_scale_m=0.016,
            radius=0.12,
            stiff=0.22,
            photo=1.45,
            range_gain=0.0,
            edge_gain=0.02,
            retention=0.075,
            rate=0.65,
            limit_m=0.015,
            foldover_threshold=0.38,
        ),
        1: LevelOptions(
            steps=9,
            carrier_scale_m=0.009,
            radius=0.09,
            stiff=0.18,
            photo=1.48,
            range_gain=0.0,
            edge_gain=0.0,
            retention=0.055,
            rate=0.63,
            limit_m=0.005,
            foldover_threshold=0.40,
        ),
        2: LevelOptions(
            steps=6,
            carrier_scale_m=0.006,
            radius=0.07,
            stiff=0.18,
            photo=1.48,
            range_gain=0.0,
            edge_gain=0.0,
            retention=0.05,
            rate=0.60,
            limit_m=0.0020,
            foldover_threshold=0.42,
        ),
    }

    lvl_results = run_progressive_multires_sculpt(
        v_aligned,
        q0,
        [front_sensor],
        freedom=sculpt_free,
        observe_mask=sculpt_obs,
        cavity_mask=None,
        base_verts_ref=v_aligned,
        levels=args.levels,
        level_options=level_opts,
        strict_front_lock=True,
        front_ray_dir=cam_w.cam_toward,
        ray_blend_mask=ray_blend_l0,
    )

    # Seat eyeballs flush behind sculpted L0 eyelids + enforce clean eyeball globe clearance across L0..L2
    v_full_eyes = _seat_eyeballs_flush(adapter, full_ref_yup, skin_vidx, lvl_results[0].vertices, forward_offset_m=0.0014)

    cav_cur = cavity_mask.copy()
    ext_cur = skin_ext.copy()
    v_ref_cur = v_aligned.copy()
    q_cur = q0
    final_glb = args.trace_dir / "00_base_l0.glb"
    for r in lvl_results:
        if r.level > 0:
            op_m, q_cur = catmull_clark_operator(len(cav_cur), q_cur, smooth=False)
            cav_cur = op_m @ cav_cur
            ext_cur = op_m @ ext_cur
            op_v, _ = catmull_clark_operator(len(v_ref_cur), lvl_results[r.level - 1].quads, smooth=True)
            v_ref_cur = op_v @ lvl_results[r.level - 1].vertices
        v_clean = follow_frozen_cavities(v_ref_cur, r.vertices, r.quads, cav_cur > 0.5)
        v_clean, n_push = enforce_eyeball_clearance(
            v_clean, groups, v_full_eyes, adapter, skin_exterior_mask=ext_cur, clearance_m=0.0004
        )
        r.vertices = v_clean
        step_name = f"0{2 + r.level}_sculpt_l{r.level}.glb"
        out_p = args.trace_dir / step_name
        use_lim = bool(args.limit_surface and r.level == args.levels)
        export_clay_glb(
            v_clean, r.quads, out_p,
            adapter=adapter, v_full_eyes_yup=v_full_eyes, include_eyes=True, limit=use_lim,
        )
        final_glb = out_p
        print(
            f"[{step_name[:-4]:14s}] verts={len(v_clean)} inverted={r.inverted_tris} eye_push={n_push} "
            f"min_area={r.min_area_ratio} metrics={r.view_metrics['front']} ({r.seconds:.1f}s)",
            flush=True,
        )

    if args.publish:
        dst = PUB_DIR / "steps/step_0_front.glb"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(final_glb, dst)
        print(f"[Published MAIN] {dst}", flush=True)

    print(f"[DONE] Total elapsed {time.monotonic() - t0:.1f}s -> {final_glb}", flush=True)


if __name__ == "__main__":
    main()
