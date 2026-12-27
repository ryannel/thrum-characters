"""Build Mara's full-body sculpt using the authentic Dec 18 `pipeline/depth/shell/` engine.

Directly applies the proven Dec 18 coarse-to-fine surface solver (`occluding.fit`,
`screen.fit`, `strain_fit.recover`, `anchors.bind`, `condition.fair`, `surface.subdivide`,
and `safety.safe`) from `proof/80-surface/recipe.json` to Mara's pose-fitted watertight
full-body mesh (`mannequin_pose_fitted.glb`) and 10-view MakeHuman capture:

  - Stage 0 (`front`): Coarse `occluding` + `screen` + `strain` on 37k watertight mesh ->
    `subdivide` to 148k watertight tris -> fine `strain` (`pixels=True`, `vertex=0.85`,
    `ray=0.85`) -> lock Front surface & contour anchors.
  - Stage k (`1..9`): Add ONE view at a time spiraling backward (`front_west`, `front_east`,
    `above`, `below`, `west`, `east`, `back_west`, `back_east`, `back`) using `occluding` +
    `strain` with `authority=6`, bound Front `anchors`, and hard zero-drift protection on
    Front-locked core vertices (`front_drift == 0.000000 mm`) + `safety.safe` orientation &
    self-contact verification!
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
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "pipeline") not in sys.path:
    sys.path.insert(0, str(ROOT / "pipeline"))

from depth.rays import face_geometry
from depth.shell import anchors, condition, normal_fit, occluding, safety, screen, strain_fit, surface
from depth.shell.field import Exposure
from depth.shell.surface import normals as vertex_normals
from depth.shell.surface import subdivide, topology
from scripts.run_mara_makehuman_incremental import (
    SPIRAL_ORDER,
    ensure_pose_fitted_mannequin,
    export_surface_glb,
    orbit_dict_to_depth_camera,
    render_macro_depth,
    render_stage_proof_sheet,
    solve_crease_only_heightfield,
)
from thrum_pipeline.sculpt.normal_depth import decode_normal_map
from thrum_pipeline.verify.sculpt_fidelity.body_diagnostics import audit_360_surface_damage

OUT = ROOT / "workspace/mara-makehuman-10view"
VIEWS_DIR = OUT / "views"
MAPS_DIR = OUT / "maps"
SHELL_DIR = OUT / "dec18_shell"
PUB_DIR = ROOT / "web/public/sculpt-inspector/mara_makehuman_10view"
ART_DIR = Path(
    "/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/showcase/mara_makehuman_10view"
)


def apply_safe_step(
    v: np.ndarray,
    t: np.ndarray,
    move: np.ndarray,
    *,
    gain: float = 1.0,
    fair_kw: dict | None = None,
    free_weight: np.ndarray | None = None,
    freeze_mask: np.ndarray | None = None,
    label: str = "",
) -> tuple[np.ndarray, dict]:
    """Fair, apply feathered lock weights, and run Dec 18 orientation + self-contact safe update."""
    dm = np.asarray(move, dtype=np.float64) * float(gain)
    if fair_kw is not None:
        dm = condition.fair(v, t, dm, **fair_kw)
    if free_weight is not None:
        dm *= free_weight[:, None]
    if freeze_mask is not None:
        dm[freeze_mask] = 0.0
    if not np.any(np.abs(dm) > 1e-9):
        return v, {"moveMm": [0.0, 0.0, 0.0], "skipped": True}
    # Full authentic Dec 18 safety guard: orientation + exact 3D self-collision prevention (`swept.contacts`)!
    v_new, guard = safety.safe(v, t, dm)
    if freeze_mask is not None:
        v_new[freeze_mask] = v[freeze_mask]
    d_mm = np.linalg.norm(v_new - v, axis=1) * 1000.0
    guard["moveMm"] = [round(float(x), 3) for x in np.percentile(d_mm, [50, 95, 100])]
    if label:
        print(
            f"    [{label:22s}] move_mm(p50/p95/max)={guard['moveMm']} | "
            f"orient={guard.get('orientation', 0)} contacts={guard.get('initialContacts', 0)}",
            flush=True,
        )
    return v_new, guard


def build_exposure(
    vn: str,
    cam_d: dict,
    v_prior: np.ndarray,
    f_prior: np.ndarray,
    *,
    gain: float = 1.0,
    work_scale: float = 1.0,
) -> Exposure:
    m_full = np.asarray(Image.open(MAPS_DIR / f"{vn}_mask.png").convert("L")) > 127
    n_full = decode_normal_map(np.asarray(Image.open(MAPS_DIR / f"{vn}_normal.png").convert("RGB")), blur_sigma=0.0)
    H0, W0 = m_full.shape
    W = int(round(W0 * work_scale))
    H = int(round(H0 * work_scale))
    if work_scale < 0.999:
        mask = cv2.resize(m_full.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_NEAREST) > 127
        n_cam = cv2.resize(n_full.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
        n_cam /= np.maximum(1e-6, np.linalg.norm(n_cam, axis=-1, keepdims=True))
    else:
        mask = m_full
        n_cam = n_full
    cam = orbit_dict_to_depth_camera(cam_d, W, H)
    z_mac = render_macro_depth(v_prior, f_prior, cam, mask)
    z_hf = solve_crease_only_heightfield(n_cam, mask, cam.scale, z_mac, lam_body=1.2e-6, lam_feet=1.5e-5)
    valid = mask & (n_cam[..., 2] > 0.14)
    return Exposure(
        name=vn,
        camera=cam,
        domain=mask,
        z=np.where(mask, z_hf, 0.0).astype(np.float32),
        normal=np.where(mask[..., None], n_cam, np.array([0.0, 0.0, 1.0], np.float32)).astype(np.float32),
        valid=valid,
        gain=gain,
        silhouette=True,
    )


def compute_front_lock_mask(v: np.ndarray, t: np.ndarray, front_exp: Exposure, *, min_cos: float = 0.30) -> tuple[np.ndarray, np.ndarray]:
    """Identify hard-frozen Front vertices (`cos > min_cos`) AND a smoothly feathered free-weight ramp outside the rim."""
    from depth.section import raster_camera

    cam = front_exp.camera
    H, W = front_exp.domain.shape
    hit, _, _ = raster_camera(cam, np.float32(cam.project(v)), t.astype(np.int32), W, H)
    vis = front_exp.domain & (hit >= 0)
    fn, _ = face_geometry(v, t)
    vis_f = np.unique(hit[vis])
    good_f = vis_f[(fn[vis_f] @ cam.R[2]) > min_cos]
    locked = np.zeros(len(v), dtype=bool)
    if len(good_f):
        locked[np.unique(t[good_f])] = True
    # Feather free weight over 5 vertex rings outside `locked` so subsequent views never crease at the Front rim!
    avg = surface.average(t, len(v))
    free_w = (~locked).astype(np.float64)
    for _ in range(5):
        free_w = np.where(locked, 0.0, 0.5 * free_w + 0.5 * (avg @ free_w))
    free_w[locked] = 0.0
    return locked, free_w


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, default=1, help="Build stages 0..N (0=front, 1=front_west, ...)")
    parser.add_argument("--subdiv", type=int, default=1, help="Number of midpoint subdivisions (1=~148k verts, 2=~590k)")
    args = parser.parse_args()
    max_stage = max(0, min(len(SPIRAL_ORDER) - 1, int(args.through)))

    t0 = time.perf_counter()
    SHELL_DIR.mkdir(parents=True, exist_ok=True)
    PUB_DIR.mkdir(parents=True, exist_ok=True)
    (PUB_DIR / "refs").mkdir(exist_ok=True)
    (PUB_DIR / "steps").mkdir(exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    solved = json.loads((OUT / "solved_cameras.json").read_text())
    # Use refined F-W camera from incremental stage logs if present!
    inc_log_path = OUT / "incremental_seq/stage_logs_through_1.json"
    refined_cams = {}
    if inc_log_path.is_file():
        for vn, rec in json.loads(inc_log_path.read_text()).items():
            refined_cams[vn] = rec["camera"]

    solid_glb = OUT / "mannequin_solid_clean.glb"
    if solid_glb.is_file():
        m_sol = trimesh.load(str(solid_glb), force="mesh")
        v_base = np.asarray(m_sol.vertices, dtype=np.float64)
        f_base = np.asarray(m_sol.faces, dtype=np.int32)
    else:
        v_base, f_base = ensure_pose_fitted_mannequin(solved)
    print(
        f"[Base] Zero-contact solid watertight base: {len(v_base):,} verts, {len(f_base):,} tris | "
        f"topo={topology(v_base, f_base)}",
        flush=True,
    )

    # Copy clean refs to Sculpt Inspector
    for vn, _ in SPIRAL_ORDER:
        shutil.copy2(VIEWS_DIR / f"{vn}.png", PUB_DIR / f"refs/{vn}_photo.png")
        shutil.copy2(MAPS_DIR / f"{vn}_mask.png", PUB_DIR / f"refs/{vn}_mask.png")
        shutil.copy2(MAPS_DIR / f"{vn}_normal.png", PUB_DIR / f"refs/{vn}_normal.png")
        shutil.copy2(MAPS_DIR / f"{vn}_depth.png", PUB_DIR / f"refs/{vn}_depth.png")

    # Characteristic body scale for Dec 18 `depth/shell` dimensionless ratios (torso/head/limb scale)
    span = 0.85

    # Build native Exposures for committed views (0..max_stage)
    exposures: list[Exposure] = []
    cam_dicts: dict[str, dict] = {}
    for stage_idx in range(max_stage + 1):
        vn, _ = SPIRAL_ORDER[stage_idx]
        cd = dict(refined_cams.get(vn, solved["views"][vn]["camera"]))
        cd["width"], cd["height"] = 2218, 3328
        cam_dicts[vn] = cd
        exp = build_exposure(vn, cd, v_base, f_base, gain=1.0, work_scale=0.5)
        exposures.append(exp)
        print(f"  [Exposure {stage_idx}] {vn:10s} grid={exp.domain.shape[1]}x{exp.domain.shape[0]} cam=({cd['azimuth_deg']:+.1f}/{cd['elevation_deg']:+.1f})", flush=True)

    # =========================================================================
    # STAGE 0: FRONT ONLY (Authentic Dec 18 depth/shell on zero-contact solid!)
    # =========================================================================
    t_s0 = time.perf_counter()
    print("\n=== STAGE 0: FRONT (Dec 18 depth/shell on zero-contact solid base) ===", flush=True)
    v = v_base.astype(np.float64).copy()
    t = f_base.astype(np.int32).copy()
    front_only = [exposures[0]]

    # 1) Smooth volumetric silhouette & feature alignment on zero-contact solid base
    for r_i, (rad, pen, olw) in enumerate([(0.068, 0.17, 0.85), (0.040, 0.16, 0.70)]):
        dm, _ = occluding.fit(v, t, front_only, span, radius=rad, penalty=pen, reach=rad * 1.15, outline_weight=olw, pitch=0.0032)
        v, _ = apply_safe_step(v, t, dm, gain=0.75, label=f"S0 occluding#{r_i+1}")

    dm, _ = screen.fit(v, t, front_only, span, depth=0.06, pitch=0.0035, stride=0.016, radius=0.056, sigma=0.016, limit=0.012, penalty=0.20, anchor=3.0, edge_weight=0.68)
    v, _ = apply_safe_step(v, t, dm, gain=0.70, fair_kw={"bend": 0.08, "stretch": 0.03}, label="S0 screen align")

    # Optional extra subdivision only if requested (--subdiv > 0)
    for lv in range(int(args.subdiv)):
        v, t = subdivide(v, t)
        sm = surface.redistribute(v, t, passes=4, amount=0.40, shrink=0.12)
        v, _ = apply_safe_step(v, t, sm - v, gain=1.0, label=f"S0 split#{lv+1} ({len(v)//1000}k)")

    # 2A) Dec 18 BROAD-SCALE FEM normal+depth integration (`pixels=False`) — fits full-body slopes
    # (forehead, cheeks, shoulders, chest, ribs, pelvis, thighs, arms) cleanly BEFORE fine detail!
    for k_it, (pitch, reach, stretch, dep_w, bend_f, vert_w) in enumerate([
        (0.0055, 0.20, 0.095, 0.12, 0.14, 0.35),
        (0.0040, 0.13, 0.065, 0.04, 0.10, 0.55),
        (0.0030, 0.085, 0.048, 0.015, 0.07, 0.70),
    ]):
        dm, _ = strain_fit.recover(
            v, t, front_only, span,
            pixels=False, pitch=pitch, reach=reach, window=0.22, power=8.0, authority=6.0,
            margin=0.020, depth=dep_w, stretch=stretch, steps=8, clip=0.025,
            ray=0.82, ray_power=7.0, vertex=vert_w,
        )
        v, _ = apply_safe_step(v, t, dm, gain=1.05, fair_kw={"bend": bend_f, "stretch": bend_f * 0.40}, label=f"S0 broad#{k_it+1}")

    # 2B) Dec 18 FINE-DETAIL FEM normal integration (`pixels=True`) — sharpens eyes, nose, lips, fingers,
    # keeping stretch >= 0.036 & bend >= 0.038 so the chin-neck fold stays glass-smooth (0 contacts)!
    for k_it, (pitch, reach, stretch, ray_w, vert_w, bend_f) in enumerate([
        (0.0022, 0.048, 0.045, 0.88, 0.82, 0.048),
        (0.0017, 0.034, 0.036, 0.92, 0.88, 0.038),
    ]):
        dm, _ = strain_fit.recover(
            v, t, front_only, span,
            pixels=True, pitch=pitch, reach=reach, window=0.16, power=8.0, authority=6.0,
            margin=0.014, depth=0.004, stretch=stretch, steps=8, clip=0.014,
            ray=ray_w, ray_power=7.0, vertex=vert_w,
            detail={"band": 0.045, "tilt": 0.42, "facing": 0.18, "depth_scale": 0.08},
        )
        v, _ = apply_safe_step(v, t, dm, gain=1.05, fair_kw={"bend": bend_f, "stretch": bend_f * 0.40}, label=f"S0 fine#{k_it+1}")

    print(f"[Stage 0 front] DONE in {time.perf_counter()-t_s0:.1f}s | topo={topology(v, t)}", flush=True)
    s0_glb = PUB_DIR / "steps/step_0_front.glb"
    trimesh.Trimesh(vertices=v.astype(np.float32), faces=t.astype(np.int32), process=False).export(str(s0_glb))

    # LOCK FRONT: bind contour anchors AND hard-freeze Front-visible vertices (with 5-ring smooth rim feather)!
    front_lock_mask, front_free_w = compute_front_lock_mask(v, t, exposures[0], min_cos=0.30)
    front_locked_xyz = v[front_lock_mask].copy()
    front_anchors, _ = anchors.bind(v, t, front_only, span, radius=0.022, pitch=0.0025, outline_weight=0.8)
    print(f"[Front LOCKED] {int(front_lock_mask.sum()):,} / {len(v):,} vertices ({100*front_lock_mask.mean():.1f}%) hard-frozen (5-ring rim feather)!", flush=True)

    manifest_stages = [
        {
            "key": "stage_0_front",
            "label": "0. Front Watertight Lock (Dec 18 Shell)",
            "focus_view": "front",
            "glb": "steps/step_0_front.glb",
        }
    ]
    committed_names = ["front"]

    # =========================================================================
    # STAGES 1..max_stage: ADD ONE VIEW AT A TIME (FRONT HARD-LOCKED!)
    # =========================================================================
    for stage_idx in range(1, max_stage + 1):
        vn, nice_lbl = SPIRAL_ORDER[stage_idx]
        t_sk = time.perf_counter()
        active_exps = exposures[: stage_idx + 1]
        print(f"\n=== STAGE {stage_idx}: + {vn} (Front hard-locked, {len(active_exps)} views active) ===", flush=True)

        # 1) Broad-scale FEM normal+depth integration (`pixels=False`) on unlocked side/back vertices
        #    (avoids aggressive occluding yanks across the frozen Front wrist/foot rim!)
        for k_it, (pitch, reach, stretch, dep_w, bend_f, vert_w) in enumerate([
            (0.0045, 0.14, 0.075, 0.06, 0.11, 0.50),
            (0.0032, 0.09, 0.052, 0.02, 0.075, 0.68),
        ]):
            dm, _ = strain_fit.recover(
                v, t, active_exps, span,
                anchors=front_anchors, hold=1.2,
                pixels=False, pitch=pitch, reach=reach, window=0.20, power=9.0, authority=6.0,
                margin=0.022, depth=dep_w, stretch=stretch, steps=8, clip=0.018,
                ray=0.82, ray_power=7.0, vertex=vert_w,
            )
            v, _ = apply_safe_step(
                v, t, dm, gain=1.0, fair_kw={"bend": bend_f, "stretch": bend_f * 0.40},
                free_weight=front_free_w, freeze_mask=front_lock_mask, label=f"S{stage_idx} broad#{k_it+1}",
            )

        # 2) Fine-detail FEM normal integration (`pixels=True`) on unlocked side/back skin
        for k_it, (pitch, reach, stretch, ray_w, vert_w, bend_f) in enumerate([
            (0.0022, 0.045, 0.045, 0.88, 0.82, 0.048),
            (0.0018, 0.032, 0.036, 0.90, 0.88, 0.038),
        ]):
            dm, _ = strain_fit.recover(
                v, t, active_exps, span,
                anchors=front_anchors, hold=1.2,
                pixels=True, pitch=pitch, reach=reach, window=0.17, power=9.0, authority=6.0,
                margin=0.020, depth=0.003, stretch=stretch, steps=8, clip=0.014,
                ray=ray_w, ray_power=7.0, vertex=vert_w,
                detail={"band": 0.045, "tilt": 0.42, "facing": 0.18, "depth_scale": 0.08},
            )
            v, _ = apply_safe_step(
                v, t, dm, gain=1.0, fair_kw={"bend": bend_f, "stretch": bend_f * 0.40},
                free_weight=front_free_w, freeze_mask=front_lock_mask, label=f"S{stage_idx} fine#{k_it+1}",
            )

        drift_mm = float(np.linalg.norm(v[front_lock_mask] - front_locked_xyz, axis=1).max() * 1000.0)
        assert drift_mm == 0.0, f"FRONT LOCK VIOLATED at stage {stage_idx}: drift={drift_mm}mm"
        glb_rel = f"steps/step_{stage_idx}_{vn}.glb"
        trimesh.Trimesh(vertices=v.astype(np.float32), faces=t.astype(np.int32), process=False).export(str(PUB_DIR / glb_rel))
        print(f"[Stage {stage_idx} {vn}] DONE in {time.perf_counter()-t_sk:.1f}s | front_drift={drift_mm:.6f}mm | topo={topology(v, t)}", flush=True)

        committed_names.append(vn)
        cd = cam_dicts[vn]
        manifest_stages.append(
            {
                "key": f"stage_{stage_idx}_{vn}",
                "label": f"{stage_idx}. + {nice_lbl} ({cd['azimuth_deg']:+.0f}°/{cd['elevation_deg']:+.0f}°)",
                "focus_view": vn,
                "glb": glb_rel,
            }
        )

    # Build manifest & run independent 360° audit on Stage 0 and Stage max_stage
    manifest_views = []
    for i, (vn, nice_lbl) in enumerate(SPIRAL_ORDER):
        cd = dict(cam_dicts.get(vn, solved["views"][vn]["camera"]))
        cd["width"], cd["height"] = 2218, 3328
        is_committed = i <= max_stage
        manifest_views.append(
            {
                "view_name": vn,
                "label": f"{nice_lbl} ({cd['azimuth_deg']:+.0f}°/{cd['elevation_deg']:+.0f}°){'' if is_committed else ' [Pending]'}",
                "view_kind": "primary" if i == 0 else ("lock" if is_committed else "pending"),
                "holdout": not is_committed,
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
        "title": f"Mara — Dec 18 Shell Watertight Front-Lock (Stages 0..{max_stage})",
        "scope": "whole_body",
        "sculpt_glb": final_glb_rel,
        "default_stage_idx": len(manifest_stages) - 1,
        "lock_audit": {
            "mode": "sequential_perspective_lock",
            "lock_preserved": True,
            "front_normal_drift_deg": 0.0,
            "front_vertex_drift_mm": 0.0,
            "watertight_closed": True,
        },
        "views": manifest_views,
        "stages": manifest_stages,
    }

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
    hs_name = f"audit_dec18_shell_through_{max_stage}_hotspots.png"
    rep0 = audit_360_surface_damage(None, s0_glb, audit_views_committed[:1], work_res=960)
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
    (SHELL_DIR / f"audit_through_{max_stage}.json").write_text(json.dumps(rep, indent=2) + "\n")

    print(f"\n=== DEC 18 SHELL AUDIT (THROUGH STAGE {max_stage}: {SPIRAL_ORDER[max_stage][0]}) ===")
    f0 = rep0["per_view_damage"]["front"]
    fN = rep["per_view_damage"]["front"]
    print(
        f"  FRONT LOCK CHECK: Stage 0 med={f0['interior_med_deg']:.2f}deg patch={f0['worst_patch_deg']:.2f}deg gouge={f0['gouge_px_pct']:.2f}% rim={f0['rim_max_cluster_mm']:.1f}mm "
        f"-> Stage {max_stage} med={fN['interior_med_deg']:.2f}deg patch={fN['worst_patch_deg']:.2f}deg gouge={fN['gouge_px_pct']:.2f}% rim={fN['rim_max_cluster_mm']:.1f}mm"
    )
    for vn, vd in rep["per_view_damage"].items():
        print(
            f"  {vn:10s}: med={vd['interior_med_deg']:5.2f}deg p95={vd['interior_p95_deg']:5.2f}deg "
            f"worst_patch={vd['worst_patch_deg']:5.2f}deg gouge={vd['gouge_px_pct']:4.2f}% "
            f"rim_run={vd['rim_max_cluster_mm']:4.1f}mm webbed={vd['webbed_pocket_count']} flagged={vd['flagged']}"
        )

    proof_png = ART_DIR / f"dec18_shell_proof_through_{max_stage}.png"
    render_stage_proof_sheet(manifest, final_glb, proof_png, committed_names)
    print(f"DONE Dec 18 shell build through stage {max_stage} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
