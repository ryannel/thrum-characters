"""Asset-agnostic 3-stage multi-view shell solver ported from Dec 18-20 `pipeline/depth/shell`.

Architecture (faithful to `pipeline/clay/surface_fit.py`, `pipeline/depth/shell/deform.py`,
`pipeline/depth/shell/normal_fit.py`, and `pipeline/depth/shell/outline.py`, generalized to
work cleanly on full humanoid bodies with raised arms and legs without air-gap bleeding):

1. Stage 1 — Multi-View 3D Surface-Graph Silhouette & Depth Warp (`fit_multiview_surface_volume`):
   - Solves a smooth 3D vector displacement `dV ∈ R^{N×3}` on the mesh surface graph across
     ALL views simultaneously using outer-silhouette signed distance fields (rejecting internal
     occlusions such as an arm passing over the torso in side profiles).
   - Pins Front 2D landmarks strictly in Front's `(u, v)` image plane ONLY — leaving depth
     along Front's rays free to be locked cleanly by West, East, Back, and Oblique silhouettes!
   - Uses surface-graph stiffness (`L` + `L^2`), so adjacent limbs (inner thighs, fingers,
     raised forearms vs torso, back of ear vs skull) NEVER bleed across air gaps.
2. Stage 2 — People Pre-Lock (`align_profile_ears` called by `people_locks.py`):
   - Aligns 3D pinnae along geodesic surface onto West/East profile ear normals BEFORE any
     normal integration runs (eliminating double ears).
3. Stage 3 — Area-Weighted FEM Bounded Multi-View Normal Integration (`fit_multiview_fem_relief`):
   - Runs progressive Catmull-Clark `L0 -> L1 -> L2` normal relief across ALL views jointly:
     - Band-limited `INTER_AREA` normal sampling matched to physical vertex pitch.
     - High-power incidence weighting (`cos(θ)^power`, `power=9..10`) computed from a smooth
       guide normal so Front owns the face/front torso, West/East own sides/ears/temples,
       and Back owns the back with seamless transitions and zero temple cliffs.
     - Area-weighted FEM tangential gradient integration (`elements`) in physical world metres
       with hard smooth travel clamping (`bound * tanh(delta / bound)`).
     - Smooth neighborhood orientation-preserving backtracking (`guarded_update`) so zero
       inverted triangles are ever introduced.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, spsolve

from .sparse_multires import (
    CameraModel,
    MultiresLevelResult,
    ViewSensor,
    catmull_clark_operator,
    compute_vertex_normals,
    edge_incidence,
    oriented_area_ratio,
    quads_to_triangles,
    rasterize_triangle_id_and_depth,
    smooth_ramp,
    solve_spd_linear,
    unit_vectors,
)


# ---------------------------------------------------------------------------
# Core geometry helpers (exact port of `pipeline/depth/shell/surface.py` & `normal_fit.py`)
# ---------------------------------------------------------------------------


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a, b)


def _triangle_normals(v: np.ndarray, tris: np.ndarray) -> np.ndarray:
    n = np.zeros_like(v, dtype=np.float64)
    a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    np.add.at(n, tris[:, 0], fn)
    np.add.at(n, tris[:, 1], fn)
    np.add.at(n, tris[:, 2], fn)
    return unit_vectors(n)


def _vertex_average_matrix(tris: np.ndarray, n_verts: int) -> sparse.csr_matrix:
    i, j, k = tris[:, 0], tris[:, 1], tris[:, 2]
    r = np.concatenate([i, j, k, j, k, i])
    c = np.concatenate([j, k, i, i, j, k])
    g = sparse.coo_matrix((np.ones(len(r), dtype=np.float64), (r, c)), shape=(n_verts, n_verts)).tocsr()
    g.sum_duplicates()
    g.data[:] = 1.0
    deg = np.maximum(1.0, np.asarray(g.sum(axis=1)).ravel())
    return sparse.diags(1.0 / deg, format="csr") @ g


def _smooth_guide_normals(v: np.ndarray, tris: np.ndarray, avg_mat: sparse.csr_matrix, steps: int = 8) -> np.ndarray:
    g = _triangle_normals(v, tris)
    for _ in range(max(0, int(steps))):
        g = avg_mat @ g
    return unit_vectors(g)


def _signed_distance_px(mask_bool: np.ndarray) -> np.ndarray:
    """Signed distance in pixels: positive OUTSIDE mask, negative INSIDE mask."""
    m_u8 = mask_bool.astype(np.uint8)
    d_out = cv2.distanceTransform(1 - m_u8, cv2.DIST_L2, 5).astype(np.float32)
    d_in = cv2.distanceTransform(m_u8, cv2.DIST_L2, 5).astype(np.float32)
    # Match `pipeline/depth/registration.py:distance` convention:
    # positive means move OUTWARD to reach target silhouette (inside mask), negative means move INWARD!
    return d_in - d_out


def guarded_update(
    v: np.ndarray,
    tris: np.ndarray,
    delta: np.ndarray,
    *,
    min_area_frac: float = 0.12,
    avg_mat: sparse.csr_matrix | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact port of `pipeline/depth/shell/normal_fit.py:guarded_update`.

    Tapers any triangle that would invert or lose >88% of its oriented area smoothly
    across a 5-ring neighborhood until EVERY triangle passes cleanly.
    """
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite vertex update in guarded_update")
    step = np.asarray(delta, dtype=np.float64).copy()
    if float(np.max(np.abs(step))) < 1e-12:
        return v.copy(), {"iters": 0, "damped_verts": 0, "min_ratio": 1.0}

    a0, b0, c0 = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
    na = np.cross(b0 - a0, c0 - a0)
    na2 = np.maximum(1e-22, _dot(na, na))

    mat = avg_mat
    for it in range(25):
        prop = v + step
        a1, b1, c1 = prop[tris[:, 0]], prop[tris[:, 1]], prop[tris[:, 2]]
        nb = np.cross(b1 - a1, c1 - a1)
        ratios = _dot(na, nb) / na2
        bad = ratios <= float(min_area_frac)
        if not np.any(bad):
            damped = int(np.sum(np.linalg.norm(step - delta, axis=1) > 1e-7))
            return prop, {
                "iters": it,
                "damped_verts": damped,
                "min_ratio": round(float(ratios.min()), 4),
            }
        if it >= 10:
            step *= 0.5
            continue
        if mat is None:
            mat = _vertex_average_matrix(tris, len(v))
        w = np.zeros(len(v), dtype=np.float64)
        w[tris[bad].ravel()] = 1.0
        for _ in range(5):
            w = np.maximum(w, mat @ w)
        step *= (1.0 - 0.55 * np.sqrt(np.clip(w, 0.0, 1.0)))[:, None]

    # Final ultra-safe uniform fallback
    for div in (2.0, 4.0, 8.0, 16.0, 32.0):
        prop = v + step / div
        a1, b1, c1 = prop[tris[:, 0]], prop[tris[:, 1]], prop[tris[:, 2]]
        nb = np.cross(b1 - a1, c1 - a1)
        ratios = _dot(na, nb) / na2
        if float(ratios.min()) > 0.05:
            return prop, {"iters": 25, "uniform_div": div, "min_ratio": round(float(ratios.min()), 4)}
    return v.copy(), {"iters": 25, "rejected_all": True, "min_ratio": 1.0}


def harmonic_carry_cavities(
    v_ref: np.ndarray,
    v_cur: np.ndarray,
    quads: np.ndarray,
    cavity_mask: np.ndarray | None,
) -> np.ndarray:
    """Solve 3D discrete harmonic continuation `L_ii dV_i = -L_ie dV_e` for interior cavities."""
    if cavity_mask is None:
        return v_cur
    cav = np.asarray(cavity_mask, dtype=np.float64) > 0.5
    if not np.any(cav) or np.all(cav):
        return v_cur
    _, _, D = edge_incidence(quads, len(v_ref))
    L = (D.T @ D).tocsr()
    dv = v_cur - v_ref
    ext = ~cav
    L_ii = L[cav, :][:, cav] + sparse.eye(int(cav.sum()), format="csr") * 1e-6
    rhs = -(L[cav, :][:, ext] @ dv[ext])
    dv_cav = solve_spd_linear(L_ii, rhs)
    out = v_cur.copy()
    out[cav] = v_ref[cav] + dv_cav
    return out


# ---------------------------------------------------------------------------
# Stage 1: Multi-View 3D Surface-Graph Silhouette & Front-(u,v)-Pin Volume Warp
# ---------------------------------------------------------------------------


def _sample_bilinear_2d(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(uv[:, 0], 0.0, float(w - 1) - 1e-4)
    y = np.clip(uv[:, 1], 0.0, float(h - 1) - 1e-4)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0).astype(np.float64)
    fy = (y - y0).astype(np.float64)
    if img.ndim == 2:
        return (
            img[y0, x0] * (1.0 - fx) * (1.0 - fy)
            + img[y0, x1] * fx * (1.0 - fy)
            + img[y1, x0] * (1.0 - fx) * fy
            + img[y1, x1] * fx * fy
        )
    return (
        img[y0, x0] * ((1.0 - fx) * (1.0 - fy))[:, None]
        + img[y0, x1] * (fx * (1.0 - fy))[:, None]
        + img[y1, x0] * ((1.0 - fx) * fy)[:, None]
        + img[y1, x1] * (fx * fy)[:, None]
    )


def _resample_camera(cam: CameraModel, rw: int, rh: int) -> CameraModel:
    sx = float(rw) / float(cam.width)
    sy = float(rh) / float(cam.height)
    return CameraModel(
        cam_pos=cam.cam_pos.copy(),
        right=cam.right.copy(),
        up=cam.up.copy(),
        fwd=cam.fwd.copy(),
        width=int(rw),
        height=int(rh),
        camera_mode=cam.camera_mode,
        fx=float(cam.fx) * sx,
        cx=float(cam.cx) * sx,
        cy=float(cam.cy) * sy,
        ortho_scale_m=float(cam.ortho_scale_m),
    )


def fit_multiview_surface_volume(
    v_init: np.ndarray,
    quads: np.ndarray,
    sensors: list[ViewSensor],
    *,
    front_sensor: ViewSensor,
    front_anchors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    freedom: np.ndarray | None = None,
    cavity_mask: np.ndarray | None = None,
    passes: list[dict[str, float]] | None = None,
    span_m: float = 0.064,
    silhouette_work_res: int = 512,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Multi-scale smooth 3D surface-graph warp across ALL views simultaneously.

    Faithfully adapts `fit_controls` (`deform.py`) + `votes` (`outline.py`) to a full-body
    watertight surface graph:
    - Outer silhouette contours from EVERY view (Front, West, East, Back, Obliques) pull
      vertices along their screen-space outward contour normal (`guide - (guide·axis)*axis`).
    - Internal occlusions (e.g. an arm overlapping the torso in West/East) are automatically
      rejected via dilated z-buffer depth checks (`depth_near - z < 0.19 * span_m`) AND any
      per-sensor `exclude_mask` / `vertex_mask`.
    - Front 2D GLR facial landmarks (`front_anchors`) are pinned STRICTLY along Front's 2D
      screen axes `(cam.right, cam.up)` — NEVER pinning depth along `cam.toward`, so West,
      East, and Back cleanly determine true 3D front-to-back head/forehead/bust/torso depth!
    """
    n_v = len(v_init)
    tris = quads_to_triangles(quads)
    avg_mat = _vertex_average_matrix(tris, n_v)
    _, _, D = edge_incidence(quads, n_v)
    L = (D.T @ D).tocsr()
    L2 = (L @ L).tocsr()

    free = np.ones(n_v, dtype=np.float64) if freedom is None else np.clip(np.asarray(freedom, dtype=np.float64), 0.0, 1.0)
    if cavity_mask is not None:
        free = free * (1.0 - np.clip(np.asarray(cavity_mask, dtype=np.float64), 0.0, 1.0))

    # Precompute downsampled SDF + exclude masks at `silhouette_work_res` for fast crisp contours
    prepared: list[dict[str, Any]] = []
    for s in sensors:
        mh, mw = s.mask.shape[:2]
        sc = min(1.0, float(silhouette_work_res) / float(max(mh, mw)))
        rw = max(128, int(round(mw * sc)))
        rh = max(128, int(round(mh * sc)))
        m_small = cv2.resize(s.mask.astype(np.uint8) * 255, (rw, rh), interpolation=cv2.INTER_NEAREST) > 127
        sdf_px = _signed_distance_px(m_small)
        ex_small = None
        if float(s.exclude.max()) > 1e-4:
            ex_small = cv2.resize(s.exclude.astype(np.float32), (rw, rh), interpolation=cv2.INTER_LINEAR)
        cam_s = _resample_camera(s.cam, rw, rh)
        crop_y_s = int(round(s.bottom_crop_y * (rh / float(mh))))
        ppm = (
            float(rw) / max(1e-4, float(cam_s.ortho_scale_m))
            if cam_s.camera_mode == "ortho"
            else float(cam_s.fx) / max(0.3, float(np.linalg.norm(cam_s.cam_pos - v_init.mean(axis=0))))
        )
        prepared.append({
            "sensor": s,
            "cam": cam_s,
            "crop_y": crop_y_s,
            "mask": m_small,
            "sdf_px": sdf_px,
            "exclude": ex_small,
            "ppm": ppm,
            "is_front": (s is front_sensor),
        })

    if passes is None:
        # Multi-scale coarse-to-fine schedule:
        # 1. Coarse: smoothly aligns head Y-offset, forehead/occiput curve, torso depth, and limb silhouettes
        # 2. Medium: tightens nose/chin profile, bust, waist, hips, elbows, calves
        # 3. Fine: locks multi-view silhouettes to ~1.5-2.5 mm before ear alignment
        passes = [
            {"iters": 4, "lap": 55.0, "bih": 68.0, "step_cap_m": 0.024, "anchor_w": 24.0, "sil_w": 5.0, "damping": 0.74},
            {"iters": 4, "lap": 18.0, "bih": 22.0, "step_cap_m": 0.014, "anchor_w": 30.0, "sil_w": 7.0, "damping": 0.70},
            {"iters": 4, "lap": 5.5,  "bih": 6.5,  "step_cap_m": 0.008, "anchor_w": 36.0, "sil_w": 9.0, "damping": 0.65},
        ]

    # Assemble Front 2D screen axes `(right, up)` for `(u, v)`-only landmark pinning
    f_right = front_sensor.cam.right.astype(np.float64)
    f_up = front_sensor.cam.up.astype(np.float64)
    f_ppm = (
        float(front_sensor.cam.width) / max(1e-4, float(front_sensor.cam.ortho_scale_m))
        if front_sensor.cam.camera_mode == "ortho"
        else float(front_sensor.cam.fx) / max(0.3, float(np.linalg.norm(front_sensor.cam.cam_pos - v_init.mean(axis=0))))
    )

    v = v_init.copy()
    history: list[dict[str, Any]] = []

    for p_idx, pcfg in enumerate(passes):
        w_lap = float(pcfg["lap"])
        w_bih = float(pcfg["bih"])
        step_cap = float(pcfg["step_cap_m"])
        anchor_w = float(pcfg["anchor_w"])
        sil_w = float(pcfg["sil_w"])
        damping = float(pcfg["damping"])
        prior_scalar = (w_lap * L + w_bih * L2 + sparse.eye(n_v, format="csr") * 0.04).tocsr()

        for it in range(int(pcfg["iters"])):
            guide = _smooth_guide_normals(v, tris, avg_mat, steps=10)

            # Accumulate per-vertex 3x3 normal-equation blocks `H_i ∈ R^{3×3}` and `rhs_i ∈ R^3`
            # so directional constraints (`contour_dir · dV = ds` and `front_right · dV = du`)
            # ONLY constrain their measured direction and leave orthogonal directions 100% free!
            H = np.zeros((n_v, 3, 3), dtype=np.float64)
            rhs = np.zeros((n_v, 3), dtype=np.float64)
            view_errs: dict[str, float] = {}

            for item in prepared:
                s: ViewSensor = item["sensor"]
                cam: CameraModel = item["cam"]
                sdf_px: np.ndarray = item["sdf_px"]
                ppm: float = item["ppm"]
                rw, rh = cam.width, cam.height

                uv, depth_v = cam.project(v)
                in_frame = (uv[:, 0] > 1.0) & (uv[:, 0] < rw - 2.0) & (uv[:, 1] > 1.0) & (uv[:, 1] < rh - 2.0)
                if item["crop_y"] < rh:
                    in_frame &= uv[:, 1] < float(item["crop_y"] - 2)

                tb, zbuf = rasterize_triangle_id_and_depth(v, tris, cam)
                inside_ren = tb >= 0
                ren_sdf_px = _signed_distance_px(inside_ren)

                # Depth buffer stores smaller depth = closer to camera (distance from eye).
                # Dilate minimum depth (via erode on float32) to detect foreground occluders
                # in a 3x3 neighborhood (`outline.py:55-60` exact occlusion check!).
                z_finite = np.where(inside_ren, zbuf.astype(np.float32), np.float32(1e6))
                z_near_3x3 = cv2.erode(z_finite, np.ones((3, 3), np.uint8))

                xi = np.clip(np.rint(uv[:, 0]).astype(np.int32), 0, rw - 1)
                yi = np.clip(np.rint(uv[:, 1]).astype(np.int32), 0, rh - 1)
                # Vertex is near the front-most surface (not occluded behind an arm/limb!)
                not_occluded = (depth_v - z_near_3x3[yi, xi]) < (0.19 * span_m)

                # Grazing contour band (`outline.py:61`): vertex lies on outer rendered rim AND nearly grazing
                rim_px = _sample_bilinear_2d(ren_sdf_px, uv)
                cos_v = guide @ cam.cam_toward
                rim_w = np.exp(-np.square(np.maximum(0.0, rim_px - 1.0) / 1.8)) * np.exp(-np.square(cos_v / 0.38))

                # Signed distance to target silhouette in metres (+ = expand outward, - = pull inward)
                ds_m = _sample_bilinear_2d(sdf_px, uv) / max(1e-3, ppm)

                # Screen-space outward contour direction perpendicular to camera ray!
                cdir = guide - (cos_v[:, None] * cam.cam_toward[None, :])
                cnorm = np.linalg.norm(cdir, axis=1)
                valid_c = in_frame & not_occluded & (cnorm > 0.25) & (rim_w > 0.04)
                cdir_u = cdir / np.maximum(1e-8, cnorm)[:, None]

                w_v = np.where(valid_c, rim_w, 0.0) * float(s.view_weight) * sil_w
                w_v *= free
                if s.vertex_mask is not None:
                    w_v *= s.vertex_mask
                if item["exclude"] is not None:
                    ex_val = _sample_bilinear_2d(item["exclude"], uv)
                    w_v *= np.clip(1.0 - 0.98 * ex_val, 0.0, 1.0)

                # Robust Cauchy damping on large silhouette mismatches (prevent outlier spikes)
                w_v /= np.sqrt(1.0 + np.square(ds_m / (0.28 * span_m)))
                ds_cap = (0.35 * span_m) * np.tanh(ds_m / (0.35 * span_m))

                # Give Front authoritative silhouette weight (matching `proof/80-surface/recipe.json` authority!)
                if item["is_front"]:
                    w_v *= 2.2
                else:
                    w_v *= 0.85

                nz = np.flatnonzero(w_v > 1e-4)
                if len(nz) > 0:
                    d_nz = cdir_u[nz]
                    wn = w_v[nz]
                    H[nz] += wn[:, None, None] * (d_nz[:, :, None] * d_nz[:, None, :])
                    rhs[nz] += (wn * ds_cap[nz])[:, None] * d_nz
                    view_errs[s.name] = round(float(np.sum(np.abs(ds_m[nz]) * wn) / max(1e-8, float(wn.sum())) * 1000.0), 2)

            # Pin Front 2D GLR facial landmarks STRICTLY in Front's `(u, v)` plane (NEVER depth!)
            if front_anchors:
                for lidx, tgt_uv, lm_w in front_anchors:
                    pred_uv, _ = front_sensor.cam.project(v[lidx])
                    du_m = (tgt_uv[:, 0] - pred_uv[:, 0]) / max(1e-3, f_ppm)
                    dv_m = -(tgt_uv[:, 1] - pred_uv[:, 1]) / max(1e-3, f_ppm)
                    # Robust cap at 12 mm per step
                    du_m = 0.012 * np.tanh(du_m / 0.012)
                    dv_m = 0.012 * np.tanh(dv_m / 0.012)
                    wl = anchor_w * lm_w * free[lidx]
                    keep = wl > 1e-5
                    if np.any(keep):
                        ki = lidx[keep]
                        wk = wl[keep]
                        # Right axis constraint: (f_right · dV) = du_m
                        H[ki] += wk[:, None, None] * np.outer(f_right, f_right)[None, :, :]
                        rhs[ki] += (wk * du_m[keep])[:, None] * f_right[None, :]
                        # Up axis constraint: (f_up · dV) = dv_m
                        H[ki] += wk[:, None, None] * np.outer(f_up, f_up)[None, :, :]
                        rhs[ki] += (wk * dv_m[keep])[:, None] * f_up[None, :]

            # Freeze vertices with `free == 0` tightly
            pin_frozen = (1.0 - free) * 1e4
            H[:, 0, 0] += pin_frozen
            H[:, 1, 1] += pin_frozen
            H[:, 2, 2] += pin_frozen

            # Assemble coupled 3N x 3N SPD sparse linear system `[P + H_xx, H_xy, H_xz; ...]`
            # Block order: `[x_0..x_{N-1}, y_0..y_{N-1}, z_0..z_{N-1}]`
            blocks = [[None, None, None] for _ in range(3)]
            for a in range(3):
                for b in range(3):
                    diag_ab = sparse.diags(H[:, a, b], format="csr")
                    blocks[a][b] = (prior_scalar + diag_ab) if a == b else diag_ab
            A_3n = sparse.bmat(blocks, format="csr")
            b_3n = np.concatenate([rhs[:, 0], rhs[:, 1], rhs[:, 2]])
            # Jacobi-preconditioned CG (converges cleanly in ~60-120 iterations on 31.7k verts!)
            diag_inv = 1.0 / np.maximum(1e-8, A_3n.diagonal())
            sol, code = cg(A_3n, b_3n, M=sparse.diags(diag_inv, format="csr"), rtol=1e-4, maxiter=450)
            if code < 0 or not np.isfinite(sol).all():
                sol = spsolve(A_3n.tocsc(), b_3n)

            step = np.column_stack([sol[:n_v], sol[n_v:2 * n_v], sol[2 * n_v:]])
            step *= free[:, None]
            mag = np.linalg.norm(step, axis=1)
            scale = np.minimum(1.0, step_cap / np.maximum(1e-9, mag))
            step = (damping * scale)[:, None] * step

            # Tangential smoothing along contour to prevent mesh bunching (`outline.py:106-109`)
            u_tan = (avg_mat @ v) - v
            u_tan = u_tan - _dot(u_tan, guide)[:, None] * guide
            step += (0.12 * free)[:, None] * u_tan

            # Apply harmonic cavity continuation BEFORE guarded_update so BOTH exterior AND interior
            # cavity triangles are strictly guaranteed orientation-preserving (zero inverted tris!)
            v_cand = harmonic_carry_cavities(v, v + step, quads, cavity_mask)
            v, g_info = guarded_update(v, tris, v_cand - v, avg_mat=avg_mat)
            history.append({
                "pass": p_idx,
                "iter": it,
                "max_move_mm": round(float(np.linalg.norm(v - v_init, axis=1).max() * 1000.0), 2),
                "step_p99_mm": round(float(np.percentile(np.linalg.norm(step, axis=1), 99) * 1000.0), 2),
                "contours_mm": view_errs,
                "guard": g_info,
            })

    # Measure final Front GLR error in mm
    glr_med_mm = None
    if front_anchors:
        lidx, tgt_uv, lm_w = front_anchors[0]
        pred_uv, _ = front_sensor.cam.project(v[lidx])
        keep = lm_w > 0.05
        if np.any(keep):
            err_px = np.linalg.norm(pred_uv[keep] - tgt_uv[keep], axis=1)
            glr_med_mm = round(float(np.median(err_px) / max(1e-3, f_ppm) * 1000.0), 2)

    return v, {"passes": len(passes), "history": history, "front_glr_med_mm": glr_med_mm}


# ---------------------------------------------------------------------------
# Stage 3: Area-Weighted FEM Bounded Multi-View Normal Integration (`normal_fit.py`)
# ---------------------------------------------------------------------------


def _at_scale_sensor(sensor: ViewSensor, pitch_m: float, v_center: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Band-limit normal map & mask to working physical pitch via `INTER_AREA` (`normal_fit.py:at_scale`)."""
    h, w = sensor.mask.shape[:2]
    ppm = (
        float(w) / max(1e-4, float(sensor.cam.ortho_scale_m))
        if sensor.cam.camera_mode == "ortho"
        else float(sensor.cam.fx) / max(0.3, float(np.linalg.norm(sensor.cam.cam_pos - v_center)))
    )
    scale = min(1.0, 1.0 / max(1e-4, pitch_m * ppm))
    rows = max(64, int(round(h * scale)))
    cols = max(64, int(round(w * scale)))

    use = sensor.mask.astype(np.float32)
    m_s = cv2.resize(use, (cols, rows), interpolation=cv2.INTER_AREA)
    n_in = np.where(sensor.mask[..., None], sensor.normal_cam.astype(np.float32), 0.0)
    n_s = cv2.resize(n_in, (cols, rows), interpolation=cv2.INTER_AREA)
    n_len = np.linalg.norm(n_s, axis=2)
    n_s = n_s / np.maximum(n_len, 1e-3)[..., None]

    ex_s = None
    if float(sensor.exclude.max()) > 1e-4:
        ex_s = cv2.resize(sensor.exclude.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    ratio = np.array([float(cols) / float(w), float(rows) / float(h)], dtype=np.float64)
    return n_s, m_s, n_len, ratio, ex_s


def _collect_multiview_normals(
    v: np.ndarray,
    tris: np.ndarray,
    sensors: list[ViewSensor],
    guide: np.ndarray,
    actual: np.ndarray,
    pitch_m: float,
    *,
    power: float = 9.0,
    front_sensor: ViewSensor | None = None,
    front_authority: float = 3.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Exact port of `pipeline/depth/shell/normal_fit.py:observations + collect`.

    Accumulates ONE smooth, globally consistent world-space target normal per vertex across
    all views using `incidence^power` (smooth guide normal prevents view-switching chatter),
    exact z-buffer occlusion gating, and dilated arm-shadow exclusion on side profiles.
    """
    n_v = len(v)
    n_acc = np.zeros((n_v, 3), dtype=np.float64)
    w_acc = np.zeros(n_v, dtype=np.float64)
    peak = np.zeros(n_v, dtype=np.float64)
    owner = np.full(n_v, -1, dtype=np.int32)
    v_center = v.mean(axis=0)
    per_view_hits: dict[str, int] = {}

    for idx, s in enumerate(sensors):
        if s.normal_cam is None:
            continue
        n_s, m_s, n_len, ratio, ex_s = _at_scale_sensor(s, pitch_m, v_center)
        sh, sw = m_s.shape[:2]
        uv, depth_v = s.cam.project(v)
        coord = (uv + 0.5) * ratio[None, :] - 0.5

        large = guide @ s.cam.cam_toward
        small = actual @ s.cam.cam_toward
        ok = (
            (large > 0.02)
            & (small > -0.15)
            & (coord[:, 0] >= 0.5)
            & (coord[:, 0] <= sw - 1.5)
            & (coord[:, 1] >= 0.5)
            & (coord[:, 1] <= sh - 1.5)
        )
        if s.bottom_crop_y < s.cam.height:
            ok &= uv[:, 1] < float(s.bottom_crop_y - 2)
        if not np.any(ok):
            per_view_hits[s.name] = 0
            continue

        # Rasterize visibility z-buffer at working resolution
        z_scale = min(1.0, max(0.35, 1.8 * ratio[0]))
        zw = max(128, int(round(s.cam.width * z_scale)))
        zh = max(128, int(round(s.cam.height * z_scale)))
        cam_z = _resample_camera(s.cam, zw, zh)
        uv_z, depth_z = cam_z.project(v)
        tb, zbuf = rasterize_triangle_id_and_depth(v, tris, cam_z)
        ids = np.flatnonzero(ok)
        xi = np.clip(np.rint(uv_z[ids, 0]).astype(np.int32), 0, zw - 1)
        yi = np.clip(np.rint(uv_z[ids, 1]).astype(np.int32), 0, zh - 1)
        hit_ok = tb[yi, xi] >= 0
        gap = np.abs(depth_z[ids] - zbuf[yi, xi])
        z_tol = max(float(s.z_tol_m), 2.2 * pitch_m)
        vis = hit_ok & (gap < z_tol)
        ids = ids[vis]
        if len(ids) == 0:
            per_view_hits[s.name] = 0
            continue

        xy = coord[ids]
        rel = _sample_bilinear_2d(m_s, xy)
        dens = _sample_bilinear_2d(n_len, xy)
        loc = unit_vectors(_sample_bilinear_2d(n_s, xy))

        # Camera-space normal -> world-space normal (`cam.right, cam.up, cam.cam_toward`)
        n_world = unit_vectors(s.cam.cam_normals_to_world(loc))

        # Reject severely disagreeing grazing outliers (e.g. silhouette edge artifacts)
        ang_cos = _dot(n_world, actual[ids])
        ang_w = smooth_ramp(0.25, 0.72, ang_cos)

        inc = np.maximum(0.0, large[ids])
        auth = float(front_authority) if (front_sensor is not None and s is front_sensor) else 1.0
        w = (
            auth
            * float(s.view_weight)
            * np.power(inc, float(power))
            * np.clip(0.45 + 0.65 * small[ids], 0.0, 1.0)
            * np.clip(loc[:, 2] * 1.6, 0.0, 1.0)
            * np.clip(2.0 * rel - 1.0, 0.0, 1.0)
            * np.clip(1.25 * dens, 0.0, 1.0)
            * ang_w
        )
        if s.vertex_mask is not None:
            w *= s.vertex_mask[ids]
        if ex_s is not None:
            ex_v = _sample_bilinear_2d(ex_s, xy)
            w *= np.clip(1.0 - 0.98 * ex_v, 0.0, 1.0)

        keep = w > 1e-6
        ids = ids[keep]
        w = w[keep]
        n_world = n_world[keep]
        per_view_hits[s.name] = int(len(ids))
        if len(ids) == 0:
            continue

        w_acc[ids] += w
        n_acc[ids] += w[:, None] * n_world
        wins = w > peak[ids]
        owner[ids[wins]] = idx
        peak[ids[wins]] = w[wins]

    # Where unobserved, keep actual normal
    n_out = np.where((w_acc > 1e-6)[:, None], unit_vectors(n_acc), actual)
    return n_out, w_acc, owner, per_view_hits


def _fem_normal_elements(
    v: np.ndarray,
    tris: np.ndarray,
    guide: np.ndarray,
    target: np.ndarray,
    reach_m: float,
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Exact port of `pipeline/depth/shell/normal_fit.py:elements`.

    Area-weighted cotangent FEM normal integration in physical world metres so subdivision
    never imprints quad diagonals or shifts screen stiffness across levels!
    """
    n_v = len(v)
    n_t = len(tris)
    parts = np.empty((n_t, 3), dtype=np.float64)
    mass = np.zeros(n_v, dtype=np.float64)
    rhs = np.zeros(n_v, dtype=np.float64)
    r2 = max(1e-10, float(reach_m) ** 2)

    chunk = 80000
    for start in range(0, n_t, chunk):
        f = tris[start:start + chunk]
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        p, q, r = v[a], v[b], v[c]
        up = np.cross(q - p, r - p)
        size = np.maximum(np.linalg.norm(up, axis=1), r2 * 1e-10)
        unit_up = up / size[:, None]
        d = unit_vectors(guide[a] + guide[b] + guide[c])
        n = unit_vectors(target[a] + target[b] + target[c])
        strength = np.maximum(0.35, _dot(n, d))
        rot = np.cross(n, unit_up) / strength[:, None]
        pos = (p, q, r)
        for k in range(3):
            i = (k + 1) % 3
            j = (k + 2) % 3
            side = pos[j] - pos[i]
            # Cotangent weight = 0.5 * dot(p_i - p_k, p_j - p_k) / |2*Area|
            w_cot = 0.5 * _dot(pos[i] - pos[k], pos[j] - pos[k]) / size
            parts[start:start + len(f), i] = w_cot
            np.add.at(rhs, f[:, k], -0.5 * _dot(rot, side))
            np.add.at(mass, f[:, k], size / (6.0 * r2))

    # Clamp negative obtuse cotangents gently so the system matrix is strictly SPD
    parts = np.maximum(0.0, parts)
    rows = tris.ravel()
    cols = np.roll(tris, -1, axis=1).ravel()
    W = sparse.coo_matrix((parts.ravel(), (rows, cols)), shape=(n_v, n_v)).tocsr()
    W = W + W.T
    mat = sparse.diags(np.asarray(W.sum(axis=1)).ravel() + mass, format="csr") - W
    return mat, rhs, mass


def fit_multiview_fem_relief_pass(
    v_in: np.ndarray,
    quads: np.ndarray,
    sensors: list[ViewSensor],
    freedom: np.ndarray,
    *,
    pitch_m: float,
    reach_m: float,
    bound_m: float,
    mix: float = 0.90,
    power: float = 9.5,
    front_sensor: ViewSensor | None = None,
    front_authority: float = 3.8,
    guide_smooth_steps: int = 8,
    strength: float = 0.012,
    cavity_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Single bounded area-weighted FEM multi-view normal integration pass (`deform.py:fit_relief`)."""
    tris = quads_to_triangles(quads)
    n_v = len(v_in)
    avg_mat = _vertex_average_matrix(tris, n_v)
    actual = _triangle_normals(v_in, tris)
    guide = _smooth_guide_normals(v_in, tris, avg_mat, steps=guide_smooth_steps)

    measured, w_obs, owner, per_view_hits = _collect_multiview_normals(
        v_in, tris, sensors, guide, actual, pitch_m,
        power=power, front_sensor=front_sensor, front_authority=front_authority,
    )
    free = np.clip(np.asarray(freedom, dtype=np.float64), 0.0, 1.0)
    if cavity_mask is not None:
        free = free * (1.0 - np.clip(np.asarray(cavity_mask, dtype=np.float64), 0.0, 1.0))

    trust = free * (w_obs / (w_obs + 0.035)) * np.clip(1.75 * _dot(measured, guide), 0.0, 1.0)
    target = unit_vectors(actual + (float(mix) * trust)[:, None] * (measured - actual))

    mat, rhs, mass = _fem_normal_elements(v_in, tris, guide, target, reach_m)
    extra = np.maximum(0.0, (1.0 - free) * 10.0) + float(strength)
    A = (mat + sparse.diags(mass * extra, format="csr")).tocsr()

    diag_inv = 1.0 / np.maximum(1e-12, A.diagonal())
    delta, code = cg(A, rhs, M=sparse.diags(diag_inv, format="csr"), rtol=3e-4, maxiter=350)
    if code < 0 or not np.isfinite(delta).all():
        delta = spsolve(A.tocsc(), rhs)

    motion = float(bound_m) * np.tanh(delta / max(1e-6, float(bound_m))) * free
    v_cand = harmonic_carry_cavities(v_in, v_in + guide * motion[:, None], quads, cavity_mask)
    v_out, g_info = guarded_update(v_in, tris, v_cand - v_in, avg_mat=avg_mat)

    info = {
        "pitch_mm": round(pitch_m * 1000.0, 2),
        "reach_mm": round(reach_m * 1000.0, 2),
        "bound_mm": round(bound_m * 1000.0, 2),
        "cg_code": int(code),
        "unobserved_verts": int(np.sum(owner < 0)),
        "supported_verts": int(np.sum(trust > 0.05)),
        "motion_p50_p99_mm": [
            round(float(np.percentile(np.abs(motion), 50) * 1000.0), 3),
            round(float(np.percentile(np.abs(motion), 99) * 1000.0), 3),
        ],
        "per_view_hits": per_view_hits,
        "guard": g_info,
    }
    return v_out, info


def run_dec18_multiview_shell_sculpt(
    v_init: np.ndarray,
    quads_0: np.ndarray,
    sensors: list[ViewSensor],
    *,
    front_sensor: ViewSensor,
    sensors_volume: list[ViewSensor] | None = None,
    front_anchors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    freedom_0: np.ndarray | None = None,
    volume_freedom_0: np.ndarray | None = None,
    cavity_mask_0: np.ndarray | None = None,
    ear_align_fn: Any | None = None,
    refresh_sensors_fn: Any | None = None,
    levels: int = 2,
    span_m: float = 0.064,
    snapshots_out: list[dict[str, Any]] | None = None,
) -> tuple[list[MultiresLevelResult], dict[str, Any]]:
    """Run the complete Dec 18-20 proven 3-stage multi-view pipeline (`L0 -> L1 -> L2`).

    Stages:
      0. Parametric Base (`v_init`)
      1. Multi-View 3D Surface-Graph Silhouette & Front-(u,v) Pin Warp (`fit_multiview_surface_volume`)
      2. Geodesic Profile Ear Alignment (`ear_align_fn`, when supplied)
      3. Progressive Area-Weighted FEM Bounded Multi-View Normal Relief (`L0 -> L1 -> L2`)
    """
    n0 = len(v_init)
    free0 = np.ones(n0, dtype=np.float64) if freedom_0 is None else np.asarray(freedom_0, dtype=np.float64)
    vol_free0 = free0 if volume_freedom_0 is None else np.asarray(volume_freedom_0, dtype=np.float64)
    cav0 = None if cavity_mask_0 is None else np.asarray(cavity_mask_0, dtype=np.float64)

    def _snap(name: str, label: str, verts: np.ndarray, quads: np.ndarray, lvl: int, desc: str = "") -> None:
        if snapshots_out is not None:
            snapshots_out.append({
                "key": name,
                "step_id": name,
                "label": label,
                "level": lvl,
                "description": desc or label,
                "vertices": verts.copy(),
                "quads": quads.copy(),
            })

    _snap("template", "0. Parametric Base", v_init, quads_0, 0, "Stage A GNM Body v4 identity + raised-arm pose.")

    # Stage 1: Multi-View 3D Silhouette + Front-(u,v) Pin Warp across ALL views simultaneously
    v_vol, vol_audit = fit_multiview_surface_volume(
        v_init,
        quads_0,
        sensors_volume if sensors_volume is not None else sensors,
        front_sensor=front_sensor,
        front_anchors=front_anchors,
        freedom=vol_free0,
        cavity_mask=cav0,
        span_m=span_m,
    )
    _snap("step_1_volume", "1. 360° Silhouette Fit", v_vol, quads_0, 0, "Dec 18 multi-view 3D outer-silhouette warp with Front (u,v) GLR lock.")

    # Stage 2: Geodesic Profile Ear Alignment (BEFORE normal relief!)
    ear_audit: dict[str, Any] = {"applied": False}
    if ear_align_fn is not None:
        v_ear, ear_audit = ear_align_fn(v_vol, quads_0)
    else:
        v_ear = v_vol.copy()
    _snap("step_2_ears", "2. + Ear Alignment", v_ear, quads_0, 0, "Geodesic West/East profile ear normal registration before relief.")

    # Optional refresh of per-view occlusion/arm-shadow masks on the aligned Stage 1+2 mesh!
    sensors_cur = refresh_sensors_fn(v_ear, quads_0, sensors) if refresh_sensors_fn is not None else sensors

    # Stage 3: Progressive Bounded FEM Multi-View Normal Integration (`L0 -> L1 -> L2`)
    # Uses `authority = 3.8` on Front (matching `proof/80-surface/recipe.json`'s `authority: 4`)
    # + `power = 10` view dominance + bounded `bound * tanh` displacement!
    level_schedules: dict[int, list[dict[str, float]]] = {
        0: [
            {"pitch_m": 0.0045, "reach_m": 0.032, "bound_m": 0.0075, "mix": 0.88, "power": 9.0, "smooth": 8},
            {"pitch_m": 0.0032, "reach_m": 0.022, "bound_m": 0.0055, "mix": 0.90, "power": 9.5, "smooth": 6},
            {"pitch_m": 0.0026, "reach_m": 0.016, "bound_m": 0.0042, "mix": 0.92, "power": 10.0, "smooth": 5},
        ],
        1: [
            {"pitch_m": 0.0018, "reach_m": 0.013, "bound_m": 0.0040, "mix": 0.92, "power": 10.0, "smooth": 4},
            {"pitch_m": 0.0013, "reach_m": 0.009, "bound_m": 0.0030, "mix": 0.93, "power": 10.0, "smooth": 3},
            {"pitch_m": 0.0010, "reach_m": 0.0065, "bound_m": 0.0022, "mix": 0.93, "power": 10.0, "smooth": 2},
        ],
        2: [
            {"pitch_m": 0.0008, "reach_m": 0.0055, "bound_m": 0.0022, "mix": 0.94, "power": 10.0, "smooth": 2},
            {"pitch_m": 0.0006, "reach_m": 0.0038, "bound_m": 0.0016, "mix": 0.94, "power": 10.0, "smooth": 1},
            {"pitch_m": 0.0005, "reach_m": 0.0028, "bound_m": 0.0012, "mix": 0.94, "power": 10.0, "smooth": 1},
        ],
    }

    # Feather cavity mask gently by 1 ring + freeze tight closed lip/nostril slit so teeth NEVER expose!
    from .sparse_multires import feather_protection_mask, opposed_surface_clearance
    slit_guard_0 = opposed_surface_clearance(v_ear, quads_0, width_lo=0.0015, width_hi=0.0042)
    relief_free_0 = free0 * slit_guard_0
    if cav0 is not None:
        cav_feathered_0 = feather_protection_mask(cav0, quads_0, rings=2, decay=0.65)
        relief_free_0 = relief_free_0 * (1.0 - 0.85 * cav_feathered_0)

    results: list[MultiresLevelResult] = []
    relief_audit: dict[str, Any] = {}
    v_cur = v_ear.copy()
    q_cur = quads_0.copy()
    free_cur = relief_free_0.copy()
    cav_cur = None if cav0 is None else cav0.copy()
    front_cur = front_sensor
    for s in sensors_cur:
        if s.name == front_sensor.name:
            front_cur = s
            break

    for lvl in range(int(levels) + 1):
        if lvl > 0:
            op_v, q_next = catmull_clark_operator(len(v_cur), q_cur, smooth=True)
            op_f, _ = catmull_clark_operator(len(v_cur), q_cur, smooth=False)
            v_cur = op_v @ v_cur
            free_cur = np.clip(op_f @ free_cur, 0.0, 1.0)
            cav_cur = None if cav_cur is None else np.clip(op_f @ cav_cur, 0.0, 1.0)
            # Subdivide per-sensor vertex masks linearly so arm/head masks carry cleanly to L1 & L2
            new_sensors: list[ViewSensor] = []
            for s in sensors_cur:
                vm_next = None if s.vertex_mask is None else np.clip(op_f @ s.vertex_mask, 0.0, 1.0)
                ns = ViewSensor(
                    s.name,
                    s.cam,
                    s.mask,
                    normal_cam=s.normal_cam,
                    depth_near=s.depth_near,
                    exclude_mask=s.exclude if float(s.exclude.max()) > 1e-4 else None,
                    bottom_crop_y=s.bottom_crop_y,
                    view_weight=s.view_weight,
                    z_tol_m=s.z_tol_m,
                    vertex_mask=vm_next,
                    exclude_raster_verts=None,
                )
                if s is front_cur:
                    front_cur = ns
                new_sensors.append(ns)
            sensors_cur = new_sensors
            q_cur = q_next

        t_lvl = time.time()
        v_lvl_start = v_cur.copy()
        lvl_passes_info: list[dict[str, Any]] = []
        for pcfg in level_schedules.get(lvl, level_schedules[2]):
            v_cur, pinfo = fit_multiview_fem_relief_pass(
                v_cur,
                q_cur,
                sensors_cur,
                free_cur,
                pitch_m=float(pcfg["pitch_m"]),
                reach_m=float(pcfg["reach_m"]),
                bound_m=float(pcfg["bound_m"]),
                mix=float(pcfg["mix"]),
                power=float(pcfg["power"]),
                front_sensor=front_cur,
                front_authority=3.8,
                guide_smooth_steps=int(pcfg["smooth"]),
                cavity_mask=cav_cur,
            )
            lvl_passes_info.append(pinfo)

        ratios = oriented_area_ratio(v_lvl_start, v_cur, quads_to_triangles(q_cur))
        inv_cnt = int(np.sum(ratios <= 0.0))
        results.append(
            MultiresLevelResult(
                level=lvl,
                vertices=v_cur.copy(),
                quads=q_cur.copy(),
                delta=(v_cur - v_lvl_start).copy(),
                freedom=free_cur.copy(),
                min_area_ratio=round(float(ratios.min()), 4),
                inverted_tris=inv_cnt,
                seconds=round(time.time() - t_lvl, 2),
                step_logs=lvl_passes_info,
                view_metrics={},
            )
        )
        relief_audit[f"level_{lvl}"] = {
            "verts": len(v_cur),
            "inverted_tris": inv_cnt,
            "min_area_ratio": round(float(ratios.min()), 4),
            "passes": lvl_passes_info,
        }
        lvl_labels = {
            0: ("step_3_relief_l0", "3. + L0 Macro Relief"),
            1: ("step_4_relief_l1", "4. + L1 Mid Relief"),
            2: ("step_5_relief_l2", "5. + L2 Final Micro-Relief"),
        }
        sid, slabel = lvl_labels.get(lvl, (f"step_{3 + lvl}_relief_l{lvl}", f"{3 + lvl}. + L{lvl} Relief"))
        _snap(sid, slabel, v_cur, q_cur, lvl)

    audit = {
        "mode": "dec18_multiview",
        "volume_warp": vol_audit,
        "ear_alignment": ear_audit,
        "relief": relief_audit,
    }
    return results, audit
