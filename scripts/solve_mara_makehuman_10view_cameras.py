"""Solve exact 5-DOF rigid cameras for all 10 Mara views against the closed 3D MakeHuman mannequin.

Prevents the incomplete-shell bias where optimizing IoU against an open Front sheet pulls
side/oblique views (`west`, `east`, `front_west`, `front_east`) back toward Front.
Also exports a labeled 10-view visual verification sheet (`camera_solve_vs_mannequin.png`)
and saves `workspace/mara-makehuman-10view/solved_cameras.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thrum_pipeline.sculpt.normal_depth import decode_normal_map
from thrum_pipeline.sculpt.people_locks import gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    compute_vertex_normals,
    rasterize_triangle_id_and_depth,
    unit_vectors,
)

OUT = ROOT / "workspace/mara-makehuman-10view"
VIEWS_DIR = OUT / "views"
MAPS_DIR = OUT / "maps"
ART_DIR = Path(
    "/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/showcase/mara_makehuman_10view"
)

VIEW_ORDER = [
    "front",
    "front_west",
    "front_east",
    "above",
    "below",
    "west",
    "east",
    "back_west",
    "back_east",
    "back",
]


def load_aligned_mannequin_blender(front_cam: dict, front_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load closed 3D mannequin_makehuman.glb and align it (scale, tx, tz) to Front mask."""
    mesh = trimesh.load(str(OUT / "mannequin_makehuman.glb"), force="mesh")
    v_bl = gnm_yup_to_blender_zup_np(np.asarray(mesh.vertices, dtype=np.float64))
    f_all = np.asarray(mesh.faces, dtype=np.int32)

    ws, hs = 360, 540
    m_f = cv2.resize(front_mask.astype(np.uint8) * 255, (ws, hs), interpolation=cv2.INTER_NEAREST) > 127
    cam = CameraModel.from_orbit_dict(front_cam, width=ws, height=hs)

    def eval_align(p):
        sc, dx, dz = float(p[0]), float(p[1]), float(p[2])
        vv = v_bl * sc + np.array([dx, 0.0, dz], dtype=np.float64)
        tb, _ = rasterize_triangle_id_and_depth(vv, f_all, cam)
        hit = tb >= 0
        iou = float((hit & m_f).sum()) / max(1, int((hit | m_f).sum()))
        return 1.0 - iou

    res = minimize(eval_align, x0=[1.0, 0.0, 0.0], method="Nelder-Mead", options={"maxiter": 60})
    sc, dx, dz = [float(x) for x in res.x]
    v_al = v_bl * sc + np.array([dx, 0.0, dz], dtype=np.float64)
    vn_al = compute_vertex_normals(v_al, f_all)
    iou = 1.0 - float(res.fun)
    print(f"[Mannequin -> Front align] scale={sc:.4f} dx={dx*1000:+.1f}mm dz={dz*1000:+.1f}mm IoU={iou:.4f}", flush=True)
    return v_al, f_all, vn_al, {"scale": sc, "dx_m": dx, "dz_m": dz, "front_iou": round(iou, 4)}


def solve_view_against_mannequin(
    v_bl: np.ndarray,
    f_all: np.ndarray,
    vn_bl: np.ndarray,
    vname: str,
    init_az: float,
    init_el: float,
    base_ortho: float,
    mask_full: np.ndarray,
    n_cam_full: np.ndarray,
) -> tuple[dict, dict]:
    """Solve 5-DOF rigid orthographic camera against the COMPLETE closed 3D mannequin."""
    ws, hs = 360, 540
    m_s = cv2.resize(mask_full.astype(np.uint8) * 255, (ws, hs), interpolation=cv2.INTER_NEAREST) > 127
    n_s = cv2.resize(n_cam_full.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)
    n_s /= np.maximum(1e-6, np.linalg.norm(n_s, axis=-1, keepdims=True))

    if vname == "front":
        cd = {
            "camera_mode": "ortho",
            "mode": "ortho",
            "azimuth_deg": 0.0,
            "elevation_deg": 0.0,
            "distance_m": 4.0,
            "ortho_scale_m": base_ortho,
            "focal_mm": 85.0,
            "target_blender_m": [0.0, 0.0, 0.0],
            "target_gltf_m": [0.0, 0.0, 0.0],
            "width": mask_full.shape[1],
            "height": mask_full.shape[0],
        }
        cam = CameraModel.from_orbit_dict(cd, width=ws, height=hs)
        tb, _ = rasterize_triangle_id_and_depth(v_bl, f_all, cam)
        hit = tb >= 0
        iou = float((hit & m_s).sum()) / max(1, int((hit | m_s).sum()))
        return cd, {"iou": round(iou, 4), "med_deg": 0.0, "clamped": False}

    # Wide, physically sensible bounds around each nominal turnaround angle
    if vname in ("above", "below"):
        az_lo, az_hi = -12.0, 12.0
        el_lo, el_hi = (2.0, 42.0) if vname == "above" else (-42.0, -2.0)
        az_grid = np.array([-4.0, 0.0, 4.0])
        el_grid = np.linspace(el_lo + 2.0, el_hi - 2.0, 9)
    elif vname == "back":
        az_lo, az_hi = 165.0, 195.0
        el_lo, el_hi = -6.0, 6.0
        az_grid = np.linspace(170.0, 190.0, 5)
        el_grid = np.array([0.0])
    elif vname in ("west", "east"):
        az_lo, az_hi = init_az - 20.0, init_az + 20.0
        el_lo, el_hi = -6.0, 6.0
        az_grid = np.linspace(az_lo + 2.0, az_hi - 2.0, 9)
        el_grid = np.array([0.0])
    else:
        # 3/4 obliques (front_west, front_east, back_west, back_east): search full ±36 deg window!
        az_lo, az_hi = init_az - 36.0, init_az + 36.0
        el_lo, el_hi = -8.0, 8.0
        az_grid = np.linspace(az_lo + 2.0, az_hi - 2.0, 13)
        el_grid = np.array([0.0])

    # Precompute torso+head core weight mask (y_frac < 0.88, ignore arms-only edge drift when finding yaw)
    def eval_x(x):
        az = float(np.clip(x[0], az_lo, az_hi))
        el = float(np.clip(x[1], el_lo, el_hi))
        sf = float(np.clip(x[2], 0.90, 1.12))
        tx = float(np.clip(x[3], -0.08, 0.08))
        tz = float(np.clip(x[4], -0.08, 0.08))
        az_r = np.deg2rad(az)
        el_r = np.deg2rad(el)
        # Translate target along camera right & world up so horizontal alignment works at ALL azimuths (incl. ±90°!)
        c_right = np.array([np.cos(az_r), np.sin(az_r), 0.0], dtype=np.float64)
        tb = c_right * tx + np.array([0.0, 0.0, tz], dtype=np.float64)
        tg = np.array([tb[0], tb[2], -tb[1]], dtype=np.float64)
        cd = {
            "camera_mode": "ortho",
            "mode": "ortho",
            "azimuth_deg": az,
            "elevation_deg": el,
            "distance_m": 4.0,
            "ortho_scale_m": base_ortho * sf,
            "focal_mm": 85.0,
            "target_blender_m": tb.tolist(),
            "target_gltf_m": tg.tolist(),
            "width": mask_full.shape[1],
            "height": mask_full.shape[0],
        }
        cam = CameraModel.from_orbit_dict(cd, width=ws, height=hs)
        tb, _ = rasterize_triangle_id_and_depth(v_bl, f_all, cam)
        hit = tb >= 0
        both = hit & m_s
        n_both = int(both.sum())
        if n_both < 300:
            return 200.0, cd, {"iou": 0.0, "med_deg": 99.0}
        iou = float(n_both) / max(1, int((hit | m_s).sum()))
        hy, hx = np.nonzero(both)
        tv = f_all[tb[hy, hx]]
        nw = unit_vectors(vn_bl[tv[:, 0]] + vn_bl[tv[:, 1]] + vn_bl[tv[:, 2]])
        sn = unit_vectors(cam.world_normals_to_cam(nw))
        nr = n_s[hy, hx]
        core = (sn[:, 2] > 0.25) & (nr[:, 2] > 0.25)
        if np.any(core):
            ang = np.rad2deg(np.arccos(np.clip(np.sum(sn[core] * nr[core], axis=-1), -1.0, 1.0)))
            med = float(np.median(ang))
        else:
            med = 45.0
        # Jointly optimize silhouette overlap + surface normal orientation agreement
        loss = 0.85 * med + 60.0 * (1.0 - iou) + 8.0 * abs(sf - 1.0)
        return loss, cd, {"iou": round(iou, 4), "med_deg": round(med, 2)}

    best_x = np.array([init_az, init_el, 1.0, 0.0, 0.0], dtype=np.float64)
    best_l = 1e9
    for a in az_grid:
        for e in el_grid:
            cand = np.array([a, e, 1.0, 0.0, 0.0])
            lv, _, _ = eval_x(cand)
            if lv < best_l:
                best_l = lv
                best_x = cand

    step_vec = np.array([
        4.0 if vname not in ("above", "below") else 2.0,
        3.0 if vname in ("above", "below") else 1.5,
        0.03,
        0.04,
        0.04,
    ], dtype=np.float64)
    simplex = np.tile(best_x, (len(best_x) + 1, 1))
    for k in range(len(best_x)):
        simplex[k + 1, k] += step_vec[k]

    res = minimize(
        lambda x: eval_x(x)[0],
        x0=best_x,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "maxiter": 140, "xatol": 0.1, "fatol": 0.02},
    )
    _, best_cd, best_st = eval_x(res.x)
    az_f, el_f = best_cd["azimuth_deg"], best_cd["elevation_deg"]
    clamped = (
        abs(az_f - az_lo) < 0.2
        or abs(az_f - az_hi) < 0.2
        or (vname in ("above", "below") and (abs(el_f - el_lo) < 0.2 or abs(el_f - el_hi) < 0.2))
    )
    best_st["clamped"] = bool(clamped)
    return best_cd, best_st


def main() -> None:
    t0 = time.perf_counter()
    cams_guide = json.loads((OUT / "cameras.json").read_text())
    base_ortho = float(cams_guide["front"]["camera"]["ortho_scale_m"])
    front_mask = np.asarray(Image.open(MAPS_DIR / "front_mask.png").convert("L")) > 127
    v_al, f_all, vn_al, align_info = load_aligned_mannequin_blender(cams_guide["front"]["camera"], front_mask)

    solved = {"mannequin_align": align_info, "views": {}}
    tiles = []
    for vn in VIEW_ORDER:
        mask = np.asarray(Image.open(MAPS_DIR / f"{vn}_mask.png").convert("L")) > 127
        n_rgb = np.asarray(Image.open(MAPS_DIR / f"{vn}_normal.png").convert("RGB"))
        n_cam = decode_normal_map(n_rgb, blur_sigma=0.2)
        init_az = float(cams_guide[vn]["camera"]["azimuth_deg"])
        init_el = float(cams_guide[vn]["camera"]["elevation_deg"])
        cd, st = solve_view_against_mannequin(v_al, f_all, vn_al, vn, init_az, init_el, base_ortho, mask, n_cam)
        solved["views"][vn] = {"camera": cd, "stats": st}
        print(
            f"[{vn:10s}] nom=({init_az:+6.1f}/{init_el:+5.1f}) -> solved=({cd['azimuth_deg']:+6.1f}/{cd['elevation_deg']:+5.1f}) "
            f"scale={cd['ortho_scale_m']/base_ortho:.3f} IoU={st['iou']:.3f} med={st['med_deg']:4.1f}deg clamped={st['clamped']}",
            flush=True,
        )

        # Render overlay verification tile (green=both, red=photo only, blue=mannequin only)
        tw, th = 260, 390
        cam = CameraModel.from_orbit_dict(cd, width=tw, height=th)
        tb, _ = rasterize_triangle_id_and_depth(v_al, f_all, cam)
        hit = tb >= 0
        m_t = cv2.resize(mask.astype(np.uint8) * 255, (tw, th), interpolation=cv2.INTER_NEAREST) > 127
        ph_t = cv2.resize(np.asarray(Image.open(VIEWS_DIR / f"{vn}.png").convert("RGB")), (tw, th), interpolation=cv2.INTER_AREA)
        ov = (ph_t.astype(np.float32) * 0.55).astype(np.uint8)
        ov[hit & m_t] = np.clip(ov[hit & m_t].astype(np.int32) + np.array([0, 95, 25]), 0, 255).astype(np.uint8)
        ov[m_t & ~hit] = np.clip(ov[m_t & ~hit].astype(np.int32) + np.array([150, 20, 20]), 0, 255).astype(np.uint8)
        ov[hit & ~m_t] = np.clip(ov[hit & ~m_t].astype(np.int32) + np.array([25, 65, 165]), 0, 255).astype(np.uint8)
        card = np.full((th + 26, tw, 3), 18, dtype=np.uint8)
        card[26:] = ov
        pil = Image.fromarray(card)
        ImageDraw.Draw(pil).text(
            (6, 5),
            f"{vn} ({cd['azimuth_deg']:+.0f}/{cd['elevation_deg']:+.0f}) IoU={st['iou']:.2f} {st['med_deg']:.0f}d",
            fill=(240, 244, 248),
        )
        tiles.append(np.asarray(pil))

    (OUT / "solved_cameras.json").write_text(json.dumps(solved, indent=2) + "\n")
    ART_DIR.mkdir(parents=True, exist_ok=True)
    sheet = np.concatenate([np.concatenate(tiles[:5], axis=1), np.concatenate(tiles[5:], axis=1)], axis=0)
    sp = ART_DIR / "camera_solve_vs_mannequin.png"
    Image.fromarray(sheet).save(sp)
    print(f"Saved {OUT / 'solved_cameras.json'} & {sp} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
