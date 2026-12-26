"""People-fork eye geometry, eyelid-aperture measurement, and physical wet-edge meniscus on GNM Body v4.

Cleanly ports the verified Dec 18 (`archive/dec18-head-poc`: `lids.py`, `lacrimal.py`,
`eyelid_fit.py`) and Dec 24 (`proof/100-cast/EYES.md`) eye craft onto `GNM Body v4`
with zero legacy imports:
1. `fit_eye_globe_sphere`: exact algebraic sphere fit to `GNM`'s open anterior `eye_interiors`
   hemisphere so globe center and radius (~12 mm) are anatomically exact.
2. `build_lacrimal_wet_edge_strip`: generates the 3-strip physical tear-meniscus / mucocutaneous
   lid margin (`outer -> ridge -> wet -> inner`) bridging the eyelid rim smoothly onto the
   eyeball surface with a medial tear lake and zero grazing-angle gap.
3. `measure_iris_and_pupil_radius_mm`: radial gradient step detector estimating physical iris
   and pupil radii directly from the subject's front photograph at known inter-ocular scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .sparse_multires import smooth_ramp, unit_vectors


@dataclass(frozen=True)
class EyeGlobeFit:
    side: str               # "left" | "right"
    center_bl: np.ndarray   # (3,) Blender Z-up metres
    radius_m: float         # anatomical ~0.0115 - 0.0130 m
    rim_vidx: np.ndarray    # ordered eyelid border vertex indices (into full GNM or skin)


def fit_eye_globe_sphere(eye_interior_verts_bl: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact algebraic sphere fit `(center_bl, radius_m)` to an anterior eyeball hemisphere."""
    pts = np.asarray(eye_interior_verts_bl, dtype=np.float64)
    if len(pts) < 12:
        raise ValueError("Need at least 12 eye vertices for algebraic sphere fit")
    A = np.column_stack([2.0 * pts, np.ones(len(pts))])
    rhs = np.einsum("ij,ij->i", pts, pts)
    sol, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
    center = sol[:3]
    radius = float(math.sqrt(max(1e-8, float(sol[3] + np.dot(center, center)))))
    return center, radius


def extract_ordered_eyelid_rim(
    skin_verts_bl: np.ndarray,
    skin_quads: np.ndarray,
    skin_groups: dict[str, np.ndarray],
    eye_center_bl: np.ndarray,
    *,
    side: str,
) -> np.ndarray:
    """Extract the closed ordered loop of exterior eyelid-margin vertices surrounding one eye.

    On `GNM Body v4`'s watertight skin shell, the boundary between `skin_exterior > 0.5`
    and `eye_sockets` (interior backing) forms a clean closed loop around each eye opening.
    """
    ext = skin_groups.get("skin_exterior", np.ones(len(skin_verts_bl))) > 0.5
    orb_key = "left_orbital_region" if side == "left" else "right_orbital_region"
    orb = skin_groups.get(orb_key, np.zeros(len(skin_verts_bl))) > 0.5

    # Boundary edges between exterior-only quads and interior eye-socket quads
    q = np.asarray(skin_quads, dtype=np.int32)
    q_ext = np.all(ext[q], axis=1)
    q_ext_only = q[q_ext]

    directed = np.concatenate(
        [q_ext_only[:, [0, 1]], q_ext_only[:, [1, 2]], q_ext_only[:, [2, 3]], q_ext_only[:, [3, 0]]],
        axis=0,
    )
    undir = np.sort(directed, axis=1)
    _, first, counts = np.unique(undir, axis=0, return_index=True, return_counts=True)
    bnd = directed[first[counts == 1]]

    # Keep boundary edges lying on this eye's orbital rim within 26 mm of the globe center
    d_eye = np.linalg.norm(skin_verts_bl - eye_center_bl[None, :], axis=1)
    keep = (d_eye[bnd[:, 0]] < 0.026) & (d_eye[bnd[:, 1]] < 0.026) & (orb[bnd[:, 0]] | orb[bnd[:, 1]])
    eye_edges = bnd[keep]
    if len(eye_edges) < 12:
        # Fallback: select orbital rim vertices closest to the globe anteriorly
        cand = np.flatnonzero(orb & ext & (d_eye < 0.022))
        if len(cand) < 8:
            return np.zeros((0,), dtype=np.int32)
        rel = skin_verts_bl[cand] - eye_center_bl[None, :]
        ang = np.arctan2(rel[:, 2], rel[:, 0])
        return cand[np.argsort(ang)].astype(np.int32)

    # Walk the closed boundary loop in consistent cyclic order
    nxt: dict[int, list[int]] = {}
    for u, v in eye_edges:
        nxt.setdefault(int(u), []).append(int(v))
        nxt.setdefault(int(v), []).append(int(u))

    # Pick the largest connected cycle
    visited: set[int] = set()
    best_loop: list[int] = []
    for start in nxt:
        if start in visited:
            continue
        loop = [start]
        visited.add(start)
        cur = start
        while True:
            cands = [nb for nb in nxt.get(cur, []) if nb not in visited]
            if not cands:
                break
            cur = cands[0]
            visited.add(cur)
            loop.append(cur)
        if len(loop) > len(best_loop):
            best_loop = loop
    return np.asarray(best_loop, dtype=np.int32)


def build_lacrimal_wet_edge_strip(
    rim_verts_bl: np.ndarray,
    eye_center_bl: np.ndarray,
    eye_radius_m: float,
    *,
    side: str,
) -> dict[str, Any]:
    """Build the 3-strip physical tear-meniscus / wet-edge mesh (`outer -> ridge -> wet -> inner`).

    Coordinates are in Blender Z-up metres (face looks toward `-Y`, `+X` = subject's left, `+Z` = up).
    Ported cleanly from Dec 18's `pipeline/lids.py:inner_rim` so the mucocutaneous rim rolls
    smoothly onto the eyeball with a medial tear lake and zero grazing-angle gap.
    """
    outer = np.asarray(rim_verts_bl, dtype=np.float64)
    n = len(outer)
    if n < 8:
        raise ValueError(f"Expected >= 8 ordered eyelid rim vertices; got {n}")

    sign = 1.0 if side == "left" else -1.0
    # Convert local offsets to right-handed eye frame: x_lat (+lateral), y_up (+up), z_ant (+anterior = -Y_bl)
    rel = outer - eye_center_bl[None, :]
    x_lat = rel[:, 0] * sign
    y_up = rel[:, 2]
    z_ant = -rel[:, 1]

    dx = np.abs(x_lat[:, None] - x_lat[None, :])
    hi = np.max(y_up[None, :] - 0.72 * dx, axis=1)
    lo = np.min(y_up[None, :] + 0.72 * dx, axis=1)
    # 1.0 along lower lid (where tear meniscus pools), 0.0 along upper lid
    bottom = smooth_ramp(0.0003, -0.0003, y_up - 0.5 * (hi + lo))
    # Medial caruncle / tear-lake blend (negative x_lat is toward the nose)
    corner = smooth_ramp(-0.0073, -0.0114, x_lat)
    tip = smooth_ramp(0.0144, 0.0094, np.abs(x_lat))
    roll = (0.095 + 0.905 * bottom) * (0.5 + 0.5 * tip)

    # Radial unit vector from globe center; inner strip tucks 0.18 mm inside sclera so no gap appears
    n_rad = unit_vectors(rel)
    inner_dir = unit_vectors(rel + np.array([0.0, 0.0012, 0.0])[None, :])
    inner = eye_center_bl[None, :] + inner_dir * max(0.006, eye_radius_m - 0.00018)

    arc = roll * smooth_ramp(0.0002, 0.0013, z_ant)
    # Subtle anatomical wet-edge profile (0.05-0.20 mm physical meniscus roll!)
    ridge = outer + np.column_stack([
        0.000048 * n_rad[:, 0],
        -(0.000015 + 0.000115 * arc),
        0.000145 * arc,
    ])
    wet = 0.851 * outer + 0.149 * inner + np.column_stack([
        0.000025 * n_rad[:, 0],
        0.000056 * arc,
        0.000197 * arc,
    ])

    verts_bl = np.vstack([outer, ridge, wet, inner])
    idx = np.arange(n, dtype=np.int32)
    nxt = np.roll(idx, -1)
    quads = np.vstack([np.stack([nxt, idx, idx + n, nxt + n], axis=1) + k * n for k in range(3)]).astype(np.int32)

    # Per-vertex planar eye-local UVs matching Dec 18's `lacrimal.py` 36 mm x 18 mm chart
    rel_all = verts_bl - eye_center_bl[None, :]
    u = np.clip((rel_all[:, 0] * sign) / 0.036 + 0.5, 0.005, 0.995)
    v = np.clip(rel_all[:, 2] / 0.018 + 0.5, 0.005, 0.995)
    u = u * 0.5 + (0.5 if sign > 0 else 0.0)
    uvs = np.column_stack([u, v])

    # Soft mucocutaneous vertex tint intensity (caruncle slightly warmer medially)
    intensity = (0.182 + 0.319 * bottom + 0.39 * corner) * (0.112 + 0.888 * smooth_ramp(0.0128, 0.0073, x_lat))
    c_rings = np.vstack([intensity * 0.89, intensity * 1.04, intensity, 0.47 * intensity])
    c_rings[2:] += corner * 0.213
    colors = np.minimum(1.0, c_rings.reshape(-1, 1) * np.array([[1.0, 0.945, 0.94]]))

    return {
        "side": side,
        "vertices_bl": verts_bl,
        "quads": quads,
        "uvs": uvs,
        "vertex_colors": colors,
        "ring_count": 4,
        "ring_length": n,
    }


def measure_iris_and_pupil_radius_mm(
    front_rgb: np.ndarray,
    eye_center_uv: np.ndarray,
    px_per_mm: float,
) -> dict[str, Any]:
    """Estimate physical iris and pupil radii (mm) via radial brightness-gradient step search.

    Searches exposed horizontal arcs (avoiding upper/lower lid occlusion) around `eye_center_uv`
    using the physical scale `px_per_mm` (`proof/100-cast/EYES.md` method).
    """
    h, w = front_rgb.shape[:2]
    gray = cv2.cvtColor(front_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 0.8)

    cx0, cy0 = float(eye_center_uv[0]), float(eye_center_uv[1])
    # Horizontal left/right arcs (+/- 35 deg around horizontal) stay unobstructed by upper/lower lids
    angles = np.concatenate([
        np.deg2rad(np.linspace(-32.0, 32.0, 25)),
        np.deg2rad(np.linspace(148.0, 212.0, 25)),
    ])
    ca, sa = np.cos(angles), np.sin(angles)

    best_score = -1e9
    best_iris_mm = 5.8
    best_center = (cx0, cy0)
    r_grid_mm = np.linspace(4.5, 7.2, 55)

    for dx_mm in (-0.6, 0.0, 0.6):
        for dy_mm in (-0.4, 0.0, 0.4):
            cx = cx0 + dx_mm * px_per_mm
            cy = cy0 + dy_mm * px_per_mm
            xs = cx + (r_grid_mm[:, None] * px_per_mm) * ca[None, :]
            ys = cy + (r_grid_mm[:, None] * px_per_mm) * sa[None, :]
            if xs.min() < 2 or xs.max() >= w - 2 or ys.min() < 2 or ys.max() >= h - 2:
                continue
            prof = cv2.remap(gray, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
            # Limbus is a strong positive radial gradient (dark iris -> bright sclera)
            grad = np.gradient(prof, axis=0)
            med_grad = np.median(grad, axis=1)
            k = int(np.argmax(med_grad))
            sc = float(med_grad[k])
            if sc > best_score:
                best_score = sc
                best_iris_mm = float(r_grid_mm[k])
                best_center = (cx, cy)

    # Search pupil boundary inside [1.0 mm, 0.55 * iris_mm] (dark pupil -> brighter iris)
    p_grid_mm = np.linspace(1.0, max(1.6, 0.55 * best_iris_mm), 32)
    xs_p = best_center[0] + (p_grid_mm[:, None] * px_per_mm) * ca[None, :]
    ys_p = best_center[1] + (p_grid_mm[:, None] * px_per_mm) * sa[None, :]
    if xs_p.min() >= 2 and xs_p.max() < w - 2 and ys_p.min() >= 2 and ys_p.max() < h - 2:
        prof_p = cv2.remap(gray, xs_p.astype(np.float32), ys_p.astype(np.float32), cv2.INTER_LINEAR)
        grad_p = np.median(np.gradient(prof_p, axis=0), axis=1)
        kp = int(np.argmax(grad_p))
        pupil_mm = float(p_grid_mm[kp])
    else:
        pupil_mm = round(best_iris_mm * 0.30, 2)

    return {
        "iris_radius_mm": round(best_iris_mm, 2),
        "pupil_radius_mm": round(pupil_mm, 2),
        "limbus_contrast": round(best_score, 2),
        "refined_center_uv": [round(best_center[0], 2), round(best_center[1], 2)],
    }
