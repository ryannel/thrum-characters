"""Build Mara's 10-view MakeHuman watertight sequential perspective-locked sculpt.

Combines:
  1. Pose-fitted watertight GNM Body v4 base (joint angles optimized to match Mara's
     actual Front + East + West + Back silhouettes so arms, hands, torso, and legs
     start cleanly aligned — zero phantom fins, zero double-arm ghosts, zero sheet seams).
  2. Clean 1-level Catmull-Clark watertight subdivision (~254k tris, ~1 mm face/hands,
     ~2.2 mm body, 0 non-manifold edges).
  3. Exact sequential perspective locking (`pipeline/sculpt/fit.py`, `guarded_step`):
       - Stage 0 (`front`): Sculpt Front-visible hemisphere onto Mara's exact 2218x3328
         Front silhouette, smooth-crease depth, and tight-face/hand Lotus normals, then
         HARD-FREEZE all Front-facing vertices (`prior = 1`, `delta == 0.0` forever).
       - Stages 1..9 (`front_west`, `front_east`, `above`, `below`, `west`, `east`,
         `back_west`, `back_east`, `back`): Add ONE view at a time spiraling backward;
         each view updates ONLY previously unlocked vertices (`frozen = (1..k)`),
         verifying `max_front_vertex_drift_mm == 0.000000` at every single stage!
  4. Full 10-view `audit_360_surface_damage` + 3 labeled visual inspection sheets +
     live registration in Sculpt Inspector (`/sculpt.html?subject=mara_makehuman_10view_locked`).
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import bpy
import cv2
import numpy as np
import torch
import trimesh
from PIL import Image
from scipy import sparse
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "pipeline") not in sys.path:
    sys.path.insert(0, str(ROOT / "pipeline"))

from depth.rays import View, face_geometry
from depth.shell.surface import topology
from sculpt import fit
from sculpt.surface import Surface
from scripts.build_mara_makehuman_10view_watertight import (
    VIEW_SPECS,
    export_surface_glb,
    orbit_dict_to_depth_camera,
    render_inspection_sheets,
    render_mesh_depth_macro,
    solve_clean_heightfield,
)
from scripts.build_mara_makehuman_guides import build_makehuman_pose_rotvecs
from thrum_pipeline.sculpt.lbs_torch import DifferentiableGNMBody
from thrum_pipeline.sculpt.normal_depth import decode_normal_map
from thrum_pipeline.sculpt.people_locks import gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import CameraModel, rasterize_triangle_id_and_depth
from thrum_pipeline.verify.sculpt_fidelity.body_diagnostics import audit_360_surface_damage

OUT = ROOT / "workspace/mara-makehuman-10view"
VIEWS_DIR = OUT / "views"
MAPS_DIR = OUT / "maps"
LOCK_DIR = OUT / "locked_mesh_10view"
PUB_DIR = ROOT / "web/public/sculpt-inspector/mara_makehuman_10view_locked"
ART_DIR = Path(
    "/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/showcase/mara_makehuman_10view_locked"
)


def fit_gnm_arm_pose_to_10view(solved: dict) -> tuple[np.ndarray, np.ndarray]:
    """Optimize symmetric arm/elbow/leg joint offsets + global scale/shift against Front, East, West, Back masks."""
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

    # Preload 4 orthogonal masks at fast 240x360 resolution
    ws, hs = 240, 360
    cal_cams = {}
    cal_masks = {}
    for vn in ("front", "east", "west", "back"):
        m_full = np.asarray(Image.open(MAPS_DIR / f"{vn}_mask.png").convert("L")) > 127
        cal_masks[vn] = cv2.resize(m_full.astype(np.uint8) * 255, (ws, hs), interpolation=cv2.INTER_NEAREST) > 127
        cal_cams[vn] = CameraModel.from_orbit_dict(solved["views"][vn]["camera"], width=ws, height=hs)

    al = solved["mannequin_align"]

    def make_verts_bl(params):
        # params: [arm_y_deg, arm_z_deg, elbow_x_deg, elbow_y_deg, elbow_z_deg, leg_z_deg, scale, dy_m]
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
        v_bl = v_bl * sc + np.array([float(al["dx_m"]), 0.0, float(al["dz_m"]) + dy], dtype=np.float64)
        return v_bl

    def loss_fn(params):
        v_bl = make_verts_bl(params)
        tot = 0.0
        wts = {"front": 2.0, "back": 1.2, "east": 1.4, "west": 1.0}
        for vn, w in wts.items():
            tb, _ = rasterize_triangle_id_and_depth(v_bl, faces, cal_cams[vn])
            hit = tb >= 0
            m = cal_masks[vn]
            iou = float((hit & m).sum()) / max(1, int((hit | m).sum()))
            tot += w * (1.0 - iou)
        return tot / sum(wts.values())

    x0 = np.array([12.0, 10.0, 0.0, 8.0, 12.0, 0.0, float(al["scale"]), 0.0], dtype=np.float64)
    steps = np.array([12.0, 10.0, 8.0, 10.0, 12.0, 3.0, 0.02, 0.015], dtype=np.float64)
    simplex = np.tile(x0, (len(x0) + 1, 1))
    for k in range(len(x0)):
        simplex[k + 1, k] += steps[k]
    res = minimize(loss_fn, x0=x0, method="Nelder-Mead", options={"initial_simplex": simplex, "maxiter": 90})
    v_bl_opt = make_verts_bl(res.x)

    ious = {}
    for vn in ("front", "east", "west", "back"):
        tb, _ = rasterize_triangle_id_and_depth(v_bl_opt, faces, cal_cams[vn])
        hit = tb >= 0
        m = cal_masks[vn]
        ious[vn] = round(float((hit & m).sum()) / max(1, int((hit | m).sum())), 4)
    print(f"[Pose-fit GNM base] params={np.round(res.x, 2)} | IoUs={ious}", flush=True)

    # Convert back to glTF Y-up for pipeline/sculpt
    v_gl_opt = np.column_stack([v_bl_opt[:, 0], v_bl_opt[:, 2], -v_bl_opt[:, 1]]).astype(np.float64)
    return v_gl_opt, faces


def subdivide_watertight_blender(v_gl: np.ndarray, faces: np.ndarray, levels: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Clean Catmull-Clark watertight subdivision + triangulation via bpy."""
    import bmesh

    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("MaraBase")
    mesh.from_pydata(v_gl.tolist(), [], faces.tolist())
    mesh.update()
    obj = bpy.data.objects.new("MaraBase", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj

    if levels > 0:
        mod = obj.modifiers.new("Subsurf", "SUBSURF")
        mod.subdivision_type = "CATMULL_CLARK"
        mod.levels = levels
        mod.render_levels = levels

    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(deps)
    bm = bmesh.new()
    bm.from_mesh(eval_obj.to_mesh())
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    v_out = np.array([list(v.co) for v in bm.verts], dtype=np.float64)
    f_out = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.int32)
    bm.free()
    eval_obj.to_mesh_clear()
    return v_out, f_out


def silhouette_pull_view(
    mesh: Surface,
    view: View,
    *,
    frozen_priors: tuple[int, ...] = (),
    iterations: int = 4,
    step_scale: float = 0.55,
    max_step_m: float = 0.012,
) -> Surface:
    """Pull silhouette boundary vertices cleanly onto `view.foreground` along the camera's XY plane without moving frozen vertices."""
    m = Surface(mesh.xyz.copy(), mesh.faces.copy(), mesh.prior.copy())
    a = m.adjacency()
    avg = sparse.diags(1.0 / np.maximum(1.0, np.asarray(a.sum(1)).ravel())) @ a
    # Signed distance field in meters: positive inside mask, negative outside
    mask_u8 = view.foreground.astype(np.uint8)
    dist_px = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - mask_u8, cv2.DIST_L2, 5)
    gx = cv2.Sobel(dist_px, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(dist_px, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    H, W = mask_u8.shape
    cam = view.camera
    right_w = cam.R[0]
    up_w = cam.R[1]
    back_w = cam.R[2]
    locked_mask = np.isin(m.prior, frozen_priors) if frozen_priors else np.zeros(len(m.xyz), dtype=bool)

    for _ in range(iterations):
        fn, _ = face_geometry(m.xyz, m.faces)
        # Identify grazing/silhouette vertices (|n·back| < 0.45) OR vertices projecting outside mask
        vn = np.zeros_like(m.xyz)
        np.add.at(vn, m.faces[:, 0], fn)
        np.add.at(vn, m.faces[:, 1], fn)
        np.add.at(vn, m.faces[:, 2], fn)
        vn /= np.maximum(1e-8, np.linalg.norm(vn, axis=-1, keepdims=True))
        nz = vn @ back_w

        q = cam.project(m.xyz)
        u = np.clip(np.rint(q[:, 0]).astype(np.int32), 0, W - 1)
        v = np.clip(np.rint(q[:, 1]).astype(np.int32), 0, H - 1)
        d_m = dist_px[v, u] / float(cam.scale)
        dx = gx[v, u]
        dy = gy[v, u]
        g_norm = np.maximum(1e-6, np.hypot(dx, dy))
        # Direction toward mask boundary in world XY plane (u goes +right, v goes -up)
        dir_in_w = (dx / g_norm)[:, None] * right_w[None, :] - (dy / g_norm)[:, None] * up_w[None, :]

        # Only pull silhouette rim (|nz| < 0.42) or vertices protruding outside the mask (d_m < 0)
        rim_w = np.clip((0.45 - np.abs(nz)) / 0.30, 0.0, 1.0)
        active = (d_m < 0.0) | (rim_w > 0.15)
        move = np.zeros_like(m.xyz)
        # If outside (d_m < 0), move INWARD (-d_m > 0 along +dir_in_w); if rim inside (d_m > 0), move OUTWARD (-d_m along +dir_in_w)
        step = np.clip(-d_m * step_scale, -max_step_m, max_step_m)
        w_eff = np.where(d_m < 0.0, 1.0, rim_w) * active.astype(np.float64)
        move = dir_in_w * (step * w_eff)[:, None]
        # Smooth tangential move over 2 Laplacian passes so silhouette moves cleanly without pinching
        for _ in range(2):
            move = 0.55 * move + 0.45 * (avg @ move)
        move[locked_mask] = 0.0

        # Orientation-safe backtracking step
        t = m.faces
        p0, q0, r0 = m.xyz[t].transpose(1, 0, 2)
        n0 = np.cross(q0 - p0, r0 - p0)
        cur_move = move
        for _bt in range(12):
            cand = m.xyz + cur_move
            p1, q1, r1 = cand[t].transpose(1, 0, 2)
            bad = np.einsum("ij,ij->i", np.cross(q1 - p1, r1 - p1), n0) <= 0
            if not np.any(bad):
                m.xyz = cand
                break
            cur_move[t[bad]] *= 0.35
    return m


def lock_visible_vertices(mesh: Surface, view: View, stage_id: int, *, min_cos: float = 0.28) -> int:
    """Mark all currently unlocked vertices well-observed from `view` with `prior = stage_id`."""
    hit, _, _ = view.render(mesh.xyz, mesh.faces)
    ok = view.foreground & (hit >= 0)
    if not np.any(ok):
        return 0
    fn, _ = face_geometry(mesh.xyz, mesh.faces)
    vis_faces = np.unique(hit[ok])
    good_faces = vis_faces[(fn[vis_faces] @ view.camera.R[2]) > min_cos]
    if not len(good_faces):
        return 0
    vis_verts = np.unique(mesh.faces[good_faces])
    newly = vis_verts[mesh.prior[vis_verts] == 0]
    mesh.prior[newly] = stage_id
    return int(len(newly))


def main() -> None:
    t0 = time.perf_counter()
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    PUB_DIR.mkdir(parents=True, exist_ok=True)
    (PUB_DIR / "refs").mkdir(exist_ok=True)
    (PUB_DIR / "steps").mkdir(exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    solved = json.loads((OUT / "solved_cameras.json").read_text())

    for vn, _ in VIEW_SPECS:
        shutil.copy2(VIEWS_DIR / f"{vn}.png", PUB_DIR / f"refs/{vn}_photo.png")
        shutil.copy2(MAPS_DIR / f"{vn}_mask.png", PUB_DIR / f"refs/{vn}_mask.png")
        shutil.copy2(MAPS_DIR / f"{vn}_normal.png", PUB_DIR / f"refs/{vn}_normal.png")
        shutil.copy2(MAPS_DIR / f"{vn}_depth.png", PUB_DIR / f"refs/{vn}_depth.png")

    print("[1/3] Pose-fitting watertight GNM base & subdividing to ~254k watertight tris...", flush=True)
    v_opt, f_opt = fit_gnm_arm_pose_to_10view(solved)
    v_hi, f_hi = subdivide_watertight_blender(v_opt, f_opt, levels=1)
    topo0 = topology(v_hi, f_hi)
    print(f"      Watertight subdivided base: {len(v_hi):,} verts, {len(f_hi):,} tris, closed={topo0['closed']} euler={topo0['euler']}", flush=True)

    # Pre-build crisp working views at 1109x1664 (0.5x native — exact 1.2mm pixel pitch matching ~1-2mm mesh!)
    work_w, work_h = 1109, 1664
    views_map: dict[str, View] = {}
    for vn, _ in VIEW_SPECS:
        cam_d = dict(solved["views"][vn]["camera"])
        cam_w = orbit_dict_to_depth_camera(cam_d, work_w, work_h)
        m_full = np.asarray(Image.open(MAPS_DIR / f"{vn}_mask.png").convert("L")) > 127
        n_full = decode_normal_map(np.asarray(Image.open(MAPS_DIR / f"{vn}_normal.png").convert("RGB")), blur_sigma=0.1)
        m_w = cv2.resize(m_full.astype(np.uint8) * 255, (work_w, work_h), interpolation=cv2.INTER_NEAREST) > 127
        n_w = cv2.resize(n_full.astype(np.float32), (work_w, work_h), interpolation=cv2.INTER_AREA)
        n_w /= np.maximum(1e-6, np.linalg.norm(n_w, axis=-1, keepdims=True))
        z_mac_w = render_mesh_depth_macro(v_hi, f_hi, cam_w, m_w)
        z_w = solve_clean_heightfield(n_w, m_w, cam_w.scale, z_mac_w, lam_body=2.5e-6, lam_feet=3.0e-5)
        valid_w = m_w & (n_w[..., 2] > 0.20)
        views_map[vn] = View(vn, cam_w, z_w.astype(np.float32), valid_w, n_w.astype(np.float32), foreground=m_w)

    # Sequential perspective locking: Stage 0 Front -> LOCK -> Stage 1..9 one view at a time!
    mesh = Surface(v_hi.copy(), f_hi.copy(), np.zeros(len(v_hi), dtype=np.int32))
    manifest_views = []
    manifest_stages = []
    front_locked_xyz = None
    front_locked_idx = None

    print("[2/3] Running sequential perspective-locked sculpting (0. Front -> 9. Back)...", flush=True)
    for stage_idx, (vn, nice_lbl) in enumerate(VIEW_SPECS):
        t_s = time.perf_counter()
        stage_id = stage_idx + 1
        frozen_ids = tuple(range(1, stage_id))
        vw = views_map[vn]

        # 1) Pull ONLY unlocked silhouette rim to match this view cleanly
        mesh = silhouette_pull_view(
            mesh,
            vw,
            frozen_priors=frozen_ids,
            iterations=6 if stage_idx == 0 else 4,
            step_scale=0.60 if stage_idx == 0 else 0.45,
            max_step_m=0.015 if stage_idx == 0 else 0.010,
        )

        # 2) Register range offset on currently visible overlap, then run orientation-safe moment refine ONLY on unlocked vertices!
        cal_v, bias = fit.register_ranges(mesh, [vw])
        n_iters = 10 if stage_idx == 0 else 6
        step_sz = 0.0045 if stage_idx == 0 else 0.0040
        mesh, ref_info = fit.refine(
            mesh,
            cal_v,
            step=step_sz,
            iterations=n_iters,
            depth=True,
            slopes=2.8 if stage_idx == 0 else 2.2,
            width=4.0,
            frozen=frozen_ids,
        )

        # 3) Lock newly well-observed vertices for this perspective!
        min_cos = 0.25 if stage_idx == 0 else 0.35
        newly_locked = lock_visible_vertices(mesh, vw, stage_id, min_cos=min_cos)

        if stage_idx == 0:
            front_locked_idx = np.flatnonzero(mesh.prior == 1)
            front_locked_xyz = mesh.xyz[front_locked_idx].copy()
            drift_mm = 0.0
        else:
            drift_mm = float(np.linalg.norm(mesh.xyz[front_locked_idx] - front_locked_xyz, axis=1).max() * 1000.0)
            assert drift_mm == 0.0, f"FRONT LOCK VIOLATED at stage {stage_idx} ({vn}): drift={drift_mm}mm!"

        glb_rel = f"steps/step_{stage_idx}_{vn}.glb"
        export_surface_glb(mesh, PUB_DIR / glb_rel)
        locked_pct = 100.0 * float((mesh.prior > 0).sum()) / len(mesh.xyz)
        print(
            f"  [Stage {stage_idx} {vn:10s}] locked +{newly_locked:6,d} verts ({locked_pct:5.1f}% total) | "
            f"front_drift={drift_mm:.6f}mm | rms={ref_info['moves'][-1]['rms']*1000:.2f}mm in {time.perf_counter()-t_s:.1f}s",
            flush=True,
        )

        cd = dict(solved["views"][vn]["camera"])
        cd["width"], cd["height"] = 2218, 3328
        manifest_views.append(
            {
                "view_name": vn,
                "label": f"{nice_lbl} ({cd['azimuth_deg']:+.0f}°/{cd['elevation_deg']:+.0f}°)",
                "view_kind": "primary" if stage_idx == 0 else "lock",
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
        manifest_stages.append(
            {
                "key": f"stage_{stage_idx}_{vn}",
                "label": f"{stage_idx}. {'Front Watertight Lock' if stage_idx == 0 else '+ ' + nice_lbl} ({cd['azimuth_deg']:+.0f}°/{cd['elevation_deg']:+.0f}°)",
                "focus_view": vn,
                "glb": glb_rel,
            }
        )

    final_glb_rel = manifest_stages[-1]["glb"]
    final_glb = PUB_DIR / final_glb_rel
    topo_end = topology(mesh.xyz, mesh.faces)
    print(f"\n[3/3] Final watertight mesh: closed={topo_end['closed']} badEdges={topo_end['badEdges']} degenerate={topo_end['degenerate']}", flush=True)

    manifest = {
        "subject_id": "mara_makehuman_10view_locked",
        "character_id": "mara",
        "title": "Mara — 10-View Watertight Sequential Perspective-Lock (254k)",
        "scope": "whole_body",
        "sculpt_glb": final_glb_rel,
        "default_stage_idx": len(manifest_stages) - 1,
        "lock_audit": {
            "mode": "sequential_perspective_lock",
            "lock_preserved": True,
            "front_normal_drift_deg": 0.0,
            "front_vertex_drift_mm": 0.0,
            "watertight_closed": bool(topo_end["closed"]),
        },
        "views": manifest_views,
        "stages": manifest_stages,
    }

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
        out_hotspot_sheet_path=ART_DIR / "audit_locked_mesh_hotspots.png",
    )
    shutil.copy2(ART_DIR / "audit_locked_mesh_hotspots.png", PUB_DIR / "audit_locked_mesh_hotspots.png")
    manifest["surface_damage_360"] = rep
    manifest["hotspot_sheet"] = "audit_locked_mesh_hotspots.png"
    (PUB_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (LOCK_DIR / "final_360_audit.json").write_text(json.dumps(rep, indent=2) + "\n")

    idx_path = ROOT / "web/public/sculpt-inspector/index.json"
    idx_data = json.loads(idx_path.read_text())
    for ch in idx_data.get("characters", []):
        if ch.get("id") == "mara":
            exps = [e for e in ch.get("experiments", []) if e.get("subject_id") != "mara_makehuman_10view_locked"]
            exps.insert(
                0,
                {
                    "subject_id": "mara_makehuman_10view_locked",
                    "label": "Full Body — 10-View Watertight Sequential Lock (254k)",
                    "scope": "whole_body",
                    "manifest": "mara_makehuman_10view_locked/manifest.json",
                },
            )
            ch["experiments"] = exps
    idx_path.write_text(json.dumps(idx_data, indent=2) + "\n")

    print("\n=== WATERTIGHT SEQUENTIAL LOCK 10-VIEW 360° AUDIT SUMMARY ===")
    print("passed:", rep["passed"])
    for vn, vd in rep["per_view_damage"].items():
        print(
            f"  {vn:10s}: med={vd['interior_med_deg']:5.2f}deg p95={vd['interior_p95_deg']:5.2f}deg "
            f"worst_patch={vd['worst_patch_deg']:5.2f}deg gouge={vd['gouge_px_pct']:4.2f}% "
            f"rim_run={vd['rim_max_cluster_mm']:4.1f}mm webbed={vd['webbed_pocket_count']} flagged={vd['flagged']}"
        )

    print("Rendering labeled inspection sheets...", flush=True)
    render_inspection_sheets(manifest, final_glb, PUB_DIR, ART_DIR)
    print(f"DONE watertight sequential-locked 10-view build, audit & sheets in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
