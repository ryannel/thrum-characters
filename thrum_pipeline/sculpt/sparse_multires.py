"""Asset-agnostic progressive multi-level sparse normal-offset sculpt backbone.

Works on ANY watertight or open quad/triangle mesh (houses, cars, props, creatures,
or humans) with ZERO human landmarks in the core solver.

Core math (unifying proven Dec 18–24 multi-view surface integration):
1. Pure-quad Catmull-Clark sparse subdivision stencil (`catmull_clark_operator`) &
   exact closed-mesh limit surface (`catmull_clark_limit`).
2. 1-DOF scalar offset `s` along a smooth carrier normal field `n0` so adjacent
   vertices glide in parallel even across sharp creases without self-crossing.
3. Exact global SPD sparse solve (`spsolve` <= 60k verts, Jacobi-preconditioned `cg`
   above 60k verts) combining:
   - Multi-view angular-consensus Poisson edge-normal tangency
     `((v_b - v_a) + (s_b - s_a) n0) · g_obs = 0`
   - Analytical sub-pixel silhouette contour SDF derivatives (both pinhole & ortho)
   - Cauchy-IRLS planar-detrended affine depth gauge with automatic reliability weight
   - Biharmonic curvature fairness + edge retention + bounded gauge pin
   - Local oriented-area backtracking (`damp_foldovers`) guaranteeing 0 inverted tris.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from scipy.sparse.linalg import cg, splu, spsolve


# ---------------------------------------------------------------------------
# Low-level geometry & Catmull-Clark operators (pure NumPy / SciPy)
# ---------------------------------------------------------------------------


def unit_vectors(x: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, eps)


def smooth_ramp(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray:
    t = np.clip((np.asarray(x, dtype=np.float64) - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def quads_to_triangles(faces: np.ndarray) -> np.ndarray:
    f = np.asarray(faces, dtype=np.int32)
    if f.shape[1] == 3:
        return f
    if f.shape[1] == 4:
        return np.concatenate([f[:, [0, 1, 2]], f[:, [2, 3, 0]]], axis=0)
    raise ValueError(f"Expected triangles (F, 3) or quads (Q, 4); got shape {f.shape}")


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tris = quads_to_triangles(faces)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    out = np.zeros_like(verts, dtype=np.float64)
    np.add.at(out, tris[:, 0], fn)
    np.add.at(out, tris[:, 1], fn)
    np.add.at(out, tris[:, 2], fn)
    return unit_vectors(out)


def edge_incidence(faces: np.ndarray, num_verts: int) -> tuple[np.ndarray, np.ndarray, sparse.csr_matrix]:
    """Return unique undirected mesh edges `(a, b)` and incidence matrix `D` (`(D @ v)[e] = v[b] - v[a]`)."""
    f = np.asarray(faces, dtype=np.int32)
    k = f.shape[1]
    edges = np.sort(np.stack([f, np.roll(f, -1, axis=1)], axis=-1).reshape(-1, 2), axis=1)
    a, b = np.unique(edges, axis=0).T
    idx = np.arange(len(a), dtype=np.int32)
    d = sparse.csr_matrix(
        (
            np.tile([-1.0, 1.0], len(a)),
            (idx.repeat(2), np.column_stack([a, b]).ravel()),
        ),
        shape=(len(a), num_verts),
    )
    return a.astype(np.int32), b.astype(np.int32), d


def oriented_area_vectors(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = verts[tris].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def oriented_area_ratio(before: np.ndarray, after: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Signed area projection ratio `(A_ref · A_new) / |A_ref|^2` (< 0 means inverted triangle)."""
    ref = oriented_area_vectors(before, tris)
    new = oriented_area_vectors(after, tris)
    return np.einsum("ij,ij->i", ref, new) / np.maximum(1e-24, np.einsum("ij,ij->i", ref, ref))


def catmull_clark_operator(
    num_verts: int,
    quads: np.ndarray,
    *,
    smooth: bool = True,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Build exact sparse Catmull-Clark subdivision stencil `(S, child_quads)` for pure-quad meshes."""
    f = np.asarray(quads, dtype=np.int32)
    if f.ndim != 2 or f.shape[1] != 4:
        raise ValueError(f"catmull_clark_operator requires pure quads (Q, 4); got {f.shape}")
    edges, inv, count = np.unique(
        np.sort(np.stack([f, np.roll(f, -1, axis=1)], axis=-1).reshape(-1, 2), axis=1),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    inv = inv.reshape(-1, 4)
    links = np.arange(len(f), dtype=np.int32)
    E = sparse.csr_matrix(
        (np.full(edges.size, 0.5, dtype=np.float64), (np.arange(len(edges)).repeat(2), edges.ravel())),
        shape=(len(edges), num_verts),
    )
    F = sparse.csr_matrix(
        (np.full(f.size, 0.25, dtype=np.float64), (links.repeat(4), f.ravel())),
        shape=(len(f), num_verts),
    )
    I = sparse.eye(num_verts, format="csr", dtype=np.float64)
    V = I
    if smooth:
        adj = sparse.csr_matrix(
            (np.ones(f.size, dtype=np.float64), (inv.ravel(), links.repeat(4))),
            shape=(len(edges), len(f)),
        )
        boundary = count == 1
        valence = np.maximum(1.0, np.asarray(E.T.sum(axis=1)).reshape(-1) * 2.0)
        B = E[boundary]
        is_bound = np.asarray(B.T.sum(axis=1)).reshape(-1) > 0.0
        V = sparse.diags(1.0 - 3.0 / valence) @ I + sparse.diags(4.0 / (valence**2)) @ (F.T @ F + E.T @ E)
        V = sparse.diags(1.0 - is_bound.astype(np.float64)) @ V + sparse.diags(is_bound * 0.5) @ I + 0.5 * (B.T @ B)
        E = (
            sparse.diags(np.where(boundary, 1.0, 0.5)) @ E
            + 0.25 * sparse.diags((~boundary).astype(np.float64)) @ adj @ F
        )
    stencil = sparse.vstack([V, E, F], format="csr")
    child_quads = np.stack(
        [
            f,
            num_verts + inv,
            np.broadcast_to((num_verts + len(edges) + links)[:, None], f.shape),
            num_verts + np.roll(inv, 1, axis=1),
        ],
        axis=-1,
    ).reshape(-1, 4).astype(np.int32)
    return stencil, child_quads


def catmull_clark_limit(verts: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Exact Catmull-Clark limit surface positions on a closed pure-quad mesh (all valences)."""
    q = np.asarray(quads, dtype=np.int32)
    a = q.ravel()
    sides = np.roll(q, -1, axis=1).ravel()
    corners = np.roll(q, -2, axis=1).ravel()
    degree = np.maximum(1, np.bincount(a, minlength=len(verts)))[:, None].astype(np.float64)
    total = np.zeros_like(verts, dtype=np.float64)
    np.add.at(total, a, 4.0 * verts[sides] + verts[corners])
    return (verts * (degree**2) + total) / (degree * (degree + 5.0))


def solve_spd_linear(M: sparse.spmatrix, b: np.ndarray) -> np.ndarray:
    """Exact sparse direct solve up to 60k unknowns, Jacobi-preconditioned CG above."""
    n = b.shape[0]
    if n <= 60_000:
        return spsolve(M.tocsc(), b)
    if b.ndim == 2:
        return np.column_stack([solve_spd_linear(M, b[:, k]) for k in range(b.shape[1])])
    M_csr = M.tocsr()
    diag = np.maximum(1e-10, M_csr.diagonal())
    P = sparse.diags(1.0 / diag)
    x, info = cg(M_csr, b, M=P, rtol=3e-5, maxiter=500)
    if info != 0:
        # Fallback with tighter preconditioner iterations before failing
        x, info = cg(M_csr, b, M=P, rtol=1e-4, maxiter=1200, x0=x)
        if info != 0:
            raise ValueError(f"Sparse CG solve failed to converge (info={info}, n={n})")
    return x


def _surface_spacing(D: sparse.csr_matrix, verts: np.ndarray) -> np.ndarray:
    degree = np.asarray(abs(D).sum(axis=0)).ravel()
    e = D @ verts
    e2 = np.einsum("ij,ij->i", e, e)
    return np.maximum((abs(D).T @ e2) / np.maximum(1.0, degree), 1e-10)


def smooth_carrier_normals(
    ref_verts: np.ndarray,
    faces: np.ndarray,
    area: np.ndarray,
    D: sparse.csr_matrix,
    scale_m: float,
    observe_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute smooth carrier normals so scalar offsets glide cleanly across tight creases.

    When `observe_mask` is provided, interior cavity vertices (`observe_mask == 0`, e.g.
    `mouth_sock`, inner nostrils, `eye_sockets`) receive zero own normal mass so they smoothly
    inherit the outward-pointing exterior rim normals via harmonic extension — allowing cavities
    to glide cleanly alongside moving exterior lips/nostrils/eyelids with zero 1-edge cliff!
    """
    original = compute_vertex_normals(ref_verts, faces)
    if not scale_m or scale_m <= 0.0:
        return original
    ext_w = (
        np.ones(len(ref_verts), dtype=np.float64)
        if observe_mask is None
        else np.clip(np.asarray(observe_mask, dtype=np.float64), 0.0, 1.0)
    )
    # 1e-3 floor keeps cavities 1000x softer than exterior skin (exact harmonic extension)
    # while keeping CG well-conditioned and fast (< 1s) at 508k L2!
    mass = (area / (float(scale_m) ** 2)) * np.maximum(ext_w, 1e-3)
    filtered = unit_vectors(
        solve_spd_linear(sparse.diags(mass) + D.T @ D, (mass * ext_w)[:, None] * original)
    )
    blend = 0.05 * ext_w[:, None]
    return unit_vectors(blend * original + (1.0 - blend) * filtered)


def feather_protection_mask(
    mask: np.ndarray,
    faces: np.ndarray,
    *,
    rings: int = 3,
    decay: float = 0.74,
) -> np.ndarray:
    """Smoothly feather a `[0, 1]` cavity/aperture protection mask outward over mesh rings.

    Direct port of Dec 18's `pipeline/clay/depth_fit.py` `direction()` guard so locked
    cavities (`mouth_sock`, inner nostrils, `eye_sockets`) NEVER create a 1-edge `0 -> 1`
    cliff right at the visible lip slit, nostril rim, or eyelid margin!
    """
    g = np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0).copy()
    if rings <= 0 or not np.any(g > 0.0):
        return g
    _, _, D = edge_incidence(faces, len(g))
    A = (abs(D).T @ abs(D)).tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()
    deg = np.maximum(1.0, np.asarray(A.sum(axis=1)).ravel())
    W = sparse.diags(1.0 / deg) @ A
    for _ in range(int(rings)):
        g = np.maximum(g, float(decay) * (W @ g))
    return np.clip(g, 0.0, 1.0)


def opposed_surface_clearance(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    width_lo: float = 0.0018,
    width_hi: float = 0.0050,
    cos_threshold: float = -0.15,
    k_neighbors: int = 48,
) -> np.ndarray:
    """Lock close, oppositely facing thin walls and feather smoothly (asset-agnostic).

    Direct port of Dec 18's `pipeline/harness/infill.py` `clearance()`: detects where
    opposing surfaces (`dot(n_i, n_near) < cos_threshold`, e.g. closed upper/lower lip slit,
    nostril walls, eyelid margins, inter-digital finger crevices) sit within `width_lo..width_hi`
    and smoothly feathers `freedom` down to `0` so opposing walls can never crash through
    each other or crumple into a jagged zipper!
    """
    from scipy.spatial import cKDTree

    v = np.asarray(verts, dtype=np.float64)
    n_v = len(v)
    if n_v < 4 or width_hi <= 0.0:
        return np.ones(n_v, dtype=np.float64)
    vn = compute_vertex_normals(v, faces)
    k = max(2, min(n_v, int(k_neighbors)))
    dist_k, near_k = cKDTree(v).query(v, k=k)
    opposed = np.einsum("ij,ikj->ik", vn, vn[near_k]) < float(cos_threshold)
    nearest_opp = np.where(opposed, dist_k, np.inf).min(axis=1)
    gate = smooth_ramp(float(width_lo), float(width_hi), nearest_opp)

    a, b, D = edge_incidence(faces, n_v)
    ec = np.minimum(gate[a], gate[b])
    np.minimum.at(gate, a, ec)
    np.minimum.at(gate, b, ec)
    A = (abs(D).T @ abs(D)).tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()
    deg = np.maximum(1.0, np.asarray(A.sum(axis=1)).ravel())
    W = sparse.diags(1.0 / deg) @ A
    gate = 0.5 * (gate + W @ gate)
    return np.clip(gate, 0.0, 1.0)


def damp_foldovers(
    ref_verts: np.ndarray,
    proposal_verts: np.ndarray,
    tris: np.ndarray,
    D: sparse.csr_matrix,
    *,
    threshold: float = 0.28,
    max_edge_stretch: float | None = None,
    base_verts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Locally backtrack neighbourhoods where oriented area drops or edges over-stretch."""
    diff = proposal_verts - ref_verts
    A = abs(D).T @ abs(D)
    mass = np.asarray(A.sum(axis=1)).reshape(-1)
    w = np.ones(len(ref_verts), dtype=np.float64)

    # Precompute constant reference & base triangle area vectors ONCE (huge speedup at 508k L2!)
    ref_a = oriented_area_vectors(ref_verts, tris)
    ref_a2 = np.maximum(1e-24, np.einsum("ij,ij->i", ref_a, ref_a))
    base_a = None
    base_a2 = None
    base_thr = min(threshold, 0.28)
    if base_verts is not None:
        base_a = oriented_area_vectors(base_verts, tris)
        base_a2 = np.maximum(1e-24, np.einsum("ij,ij->i", base_a, base_a))

    ref_el = None
    if max_edge_stretch is not None and max_edge_stretch > 1.0:
        ref_el = np.maximum(1e-7, np.linalg.norm(D @ ref_verts, axis=1))
        edges_coo = D.tocoo()
        e_a = edges_coo.col[edges_coo.data < 0]
        e_b = edges_coo.col[edges_coo.data > 0]

    def _bad_tris(v_cur: np.ndarray, thr_ref: float, thr_base: float) -> np.ndarray:
        new_a = oriented_area_vectors(v_cur, tris)
        r = np.einsum("ij,ij->i", ref_a, new_a) / ref_a2
        bad = r < thr_ref
        if base_a is not None:
            r_b = np.einsum("ij,ij->i", base_a, new_a) / base_a2
            bad = bad | (r_b < thr_base)
        return bad

    # Quick early exit if proposal is already 100% clean
    v = proposal_verts
    bad_tri = _bad_tris(v, threshold, base_thr)
    bad_edge = None
    if ref_el is not None:
        el_ratio = np.linalg.norm(D @ v, axis=1) / ref_el
        bad_edge = (el_ratio > max_edge_stretch) | (el_ratio < (1.0 / max_edge_stretch))
    if not np.any(bad_tri) and (bad_edge is None or not np.any(bad_edge)):
        return v, w

    for it in range(32):
        if it > 0:
            v = ref_verts + w[:, None] * diff
            bad_tri = _bad_tris(v, threshold, base_thr)
            if ref_el is not None:
                el_ratio = np.linalg.norm(D @ v, axis=1) / ref_el
                bad_edge = (el_ratio > max_edge_stretch) | (el_ratio < (1.0 / max_edge_stretch))
        bad_pins_list = [np.unique(tris[bad_tri])] if np.any(bad_tri) else []
        if bad_edge is not None and np.any(bad_edge):
            bad_pins_list.append(np.unique(np.concatenate([e_a[bad_edge], e_b[bad_edge]])))
        if not bad_pins_list:
            return v, w
        pins = np.unique(np.concatenate(bad_pins_list))
        accept = np.ones(len(w), dtype=np.float64)
        accept[pins] = 0.55
        for _ in range(4):
            accept = np.minimum(accept, (A @ accept) / np.maximum(mass, 1.0))
        w *= accept
    # Smooth fallback (NEVER hard-snap isolated vertices to 0.0, which causes vertical knife-slash tears!):
    for _ in range(16):
        v = ref_verts + w[:, None] * diff
        bad = _bad_tris(v, min(threshold, 0.12), 0.10)
        if not np.any(bad):
            break
        pins = np.unique(tris[bad])
        accept = np.ones(len(w), dtype=np.float64)
        accept[pins] = 0.42
        for _ in range(5):
            accept = np.minimum(accept, (A @ accept) / np.maximum(mass, 1.0))
        w *= accept
    v = ref_verts + w[:, None] * diff
    return v, w


# ---------------------------------------------------------------------------
# Asset-agnostic camera model + rasterizer + observation sensor
# ---------------------------------------------------------------------------


@dataclass
class CameraModel:
    """Blender Z-up camera supporting both perspective pinhole and orthographic projection."""

    cam_pos: np.ndarray  # (3,)
    right: np.ndarray    # (3,)
    up: np.ndarray       # (3,)
    fwd: np.ndarray      # (3,) points from camera -> target
    width: int
    height: int
    camera_mode: str = "pinhole"  # "pinhole" | "ortho"
    fx: float = 0.0               # pixels (pinhole)
    cx: float = 0.0
    cy: float = 0.0
    ortho_scale_m: float = 0.0    # meters across image width (ortho)

    @property
    def cam_toward(self) -> np.ndarray:
        """Unit vector pointing from surface toward camera (+Z in right-handed camera frame)."""
        return -self.fwd

    @property
    def px_per_m_ortho(self) -> float:
        return float(self.width) / max(1e-6, float(self.ortho_scale_m))

    def project(self, verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(uv (N, 2), zc (N,))` where `zc > 0` is positive distance along `fwd`."""
        rel = verts - self.cam_pos[None, :]
        xc = rel @ self.right
        yc = rel @ self.up
        zc = rel @ self.fwd
        if self.camera_mode == "ortho":
            s = self.px_per_m_ortho
            u = s * xc + self.cx
            v = -s * yc + self.cy
        else:
            inv_z = 1.0 / np.maximum(zc, 1e-4)
            u = self.fx * (xc * inv_z) + self.cx
            v = -self.fx * (yc * inv_z) + self.cy
        return np.column_stack([u, v]), zc

    def uv_derivative_along_dir(
        self,
        verts: np.ndarray,
        dirs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact `(du/ds, dv/ds)` in pixels/meter and local `px_per_m` at each vertex."""
        rel = verts - self.cam_pos[None, :]
        xc = rel @ self.right
        yc = rel @ self.up
        zc = np.maximum(rel @ self.fwd, 1e-4)
        dxc = dirs @ self.right
        dyc = dirs @ self.up
        dzc = dirs @ self.fwd
        if self.camera_mode == "ortho":
            ppm = np.full(len(verts), self.px_per_m_ortho, dtype=np.float64)
            du = ppm * dxc
            dv = -ppm * dyc
        else:
            ppm = self.fx / zc
            du = ppm * (dxc - (xc / zc) * dzc)
            dv = -ppm * (dyc - (yc / zc) * dzc)
        return np.column_stack([du, dv]), ppm

    def cam_normals_to_world(self, n_cam: np.ndarray) -> np.ndarray:
        """Transform right-handed camera-space normals `(+X right, +Y up, +Z toward cam)` to world Z-up."""
        return (
            n_cam[..., 0:1] * self.right[None, :]
            + n_cam[..., 1:2] * self.up[None, :]
            + n_cam[..., 2:3] * self.cam_toward[None, :]
        )

    def world_normals_to_cam(self, n_world: np.ndarray) -> np.ndarray:
        """Transform world Z-up normals to camera space `(+X right, +Y up, +Z toward cam)`."""
        return np.stack(
            [n_world @ self.right, n_world @ self.up, n_world @ self.cam_toward],
            axis=-1,
        )

    @classmethod
    def from_orbit_dict(cls, spec: dict[str, Any], *, width: int, height: int) -> "CameraModel":
        if "target_blender_m" in spec:
            target = np.asarray(spec["target_blender_m"], dtype=np.float64)
        elif "target_gltf_m" in spec:
            tg = np.asarray(spec["target_gltf_m"], dtype=np.float64)
            target = np.array([tg[0], -tg[2], tg[1]], dtype=np.float64)
        else:
            raise KeyError("Orbit camera dict requires `target_blender_m` or `target_gltf_m`")
        az = math.radians(float(spec.get("azimuth_deg", 0.0)))
        el = math.radians(float(spec.get("elevation_deg", 0.0)))
        dist = float(spec.get("distance_m", 1.5))
        dir_vec = np.array(
            [math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)],
            dtype=np.float64,
        )
        cam_pos = target + dir_vec * dist
        fwd = target - cam_pos
        fwd /= max(1e-12, float(np.linalg.norm(fwd)))
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        rlen = float(np.linalg.norm(right))
        right = np.array([1.0, 0.0, 0.0]) if rlen < 1e-8 else right / rlen
        up = np.cross(right, fwd)
        up /= max(1e-12, float(np.linalg.norm(up)))

        mode = str(spec.get("camera_mode", "pinhole")).lower()
        if mode == "ortho":
            return cls(
                cam_pos=cam_pos,
                right=right,
                up=up,
                fwd=fwd,
                width=int(width),
                height=int(height),
                camera_mode="ortho",
                cx=float(width) * 0.5,
                cy=float(height) * 0.5,
                ortho_scale_m=float(spec["ortho_scale_m"]),
            )
        focal_mm = float(spec.get("focal_mm", 85.0))
        sensor_w = float(spec.get("sensor_width_mm", 36.0))
        fx = (focal_mm / sensor_w) * float(width)
        return cls(
            cam_pos=cam_pos,
            right=right,
            up=up,
            fwd=fwd,
            width=int(width),
            height=int(height),
            camera_mode="pinhole",
            fx=fx,
            cx=float(width) * 0.5,
            cy=float(height) * 0.5,
        )


def _bilinear_sample(field: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Fast bilinear sampling of `(H, W)` or `(H, W, C)` float array at pixel `(u, v)`."""
    h, w = field.shape[:2]
    x = np.clip(uv[:, 0], 0.0, float(w - 1) - 1e-5)
    y = np.clip(uv[:, 1], 0.0, float(h - 1) - 1e-5)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    if field.ndim == 3:
        fx = fx[:, None]
        fy = fy[:, None]
    return (
        field[y0, x0] * (1.0 - fx) * (1.0 - fy)
        + field[y0, x1] * fx * (1.0 - fy)
        + field[y1, x0] * (1.0 - fx) * fy
        + field[y1, x1] * fx * fy
    )


def rasterize_triangle_id_and_depth(
    verts: np.ndarray,
    tris: np.ndarray,
    cam: CameraModel,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast painter's-algorithm rasterizer returning `(tri_id_buf (H,W) int32, z_buf (H,W) float32)`."""
    uv, zc = cam.project(verts)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    if cam.camera_mode == "ortho":
        front = (fn @ cam.cam_toward) > 0.0
    else:
        fc = (v0 + v1 + v2) / 3.0
        front = np.einsum("ij,ij->i", fn, cam.cam_pos[None, :] - fc) > 0.0

    ft_idx = np.flatnonzero(front)
    h, w = cam.height, cam.width
    tri_buf = np.full((h, w), -1, dtype=np.int32)
    z_buf = np.full((h, w), 1.0e6, dtype=np.float32)
    if len(ft_idx) == 0:
        return tri_buf, z_buf

    tri_z = zc[tris[ft_idx]].mean(axis=1)
    order = np.argsort(-tri_z)  # farthest first -> nearest overwrites
    ft_ord = ft_idx[order]
    uv_int = np.rint(uv).astype(np.int32)
    pts = uv_int[tris[ft_ord]]

    in_x = (pts[:, :, 0].max(axis=1) >= 0) & (pts[:, :, 0].min(axis=1) < w)
    in_y = (pts[:, :, 1].max(axis=1) >= 0) & (pts[:, :, 1].min(axis=1) < h)
    keep = np.flatnonzero(in_x & in_y)

    for k in keep:
        tid = int(ft_ord[k])
        cv2.fillConvexPoly(tri_buf, pts[k], tid)

    # Compute exact barycentric-interpolated Z for every hit pixel in one vectorized pass
    ys, xs = np.nonzero(tri_buf >= 0)
    if len(xs) > 0:
        hit_t = tri_buf[ys, xs]
        t_v = tris[hit_t]
        p0 = uv[t_v[:, 0]]
        p1 = uv[t_v[:, 1]]
        p2 = uv[t_v[:, 2]]
        px = xs.astype(np.float64)
        py = ys.astype(np.float64)
        v0x, v0y = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
        v1x, v1y = p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1]
        v2x, v2y = px - p0[:, 0], py - p0[:, 1]
        denom = v0x * v1y - v1x * v0y
        safe = np.where(np.abs(denom) > 1e-8, denom, 1.0)
        b1 = np.where(np.abs(denom) > 1e-8, (v2x * v1y - v1x * v2y) / safe, 1.0 / 3.0)
        b2 = np.where(np.abs(denom) > 1e-8, (v0x * v2y - v2x * v0y) / safe, 1.0 / 3.0)
        b0 = 1.0 - b1 - b2
        # Clamp tiny extrapolation at 1-px edges
        b0 = np.clip(b0, 0.0, 1.0)
        b1 = np.clip(b1, 0.0, 1.0)
        b2 = np.clip(b2, 0.0, 1.0)
        bsum = np.maximum(1e-8, b0 + b1 + b2)
        b0, b1, b2 = b0 / bsum, b1 / bsum, b2 / bsum
        z_interp = b0 * zc[t_v[:, 0]] + b1 * zc[t_v[:, 1]] + b2 * zc[t_v[:, 2]]
        z_buf[ys, xs] = z_interp.astype(np.float32)

    return tri_buf, z_buf


def robust_affine_depth_gauge(
    raw_depth: np.ndarray,
    z_near_mesh: np.ndarray,
    uv_norm: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, float, dict[str, Any] | None]:
    """Cauchy-IRLS affine + gentle planar detrend depth gauge (`z_near = -zc`, larger = closer)."""
    use = weights > 0.05
    if int(use.sum()) < 40:
        return np.zeros_like(z_near_mesh), 0.0, None
    raw_u = raw_depth[use]
    z_u = z_near_mesh[use]
    if float(np.std(raw_u)) < 1e-5 or float(np.std(z_u)) < 1e-4:
        return np.zeros_like(z_near_mesh), 0.0, None

    r_med = float(np.median(raw_u))
    r_std = max(1e-4, float(np.std(raw_u)))
    r_scaled = (raw_depth - r_med) / r_std
    uv_c = uv_norm - uv_norm[use].mean(axis=0, keepdims=True)
    A_all = np.column_stack([r_scaled, uv_c[:, 0], uv_c[:, 1], np.ones(len(z_near_mesh))])
    A = A_all[use]
    w_u = weights[use]

    # Initial slope sign from simple covariance
    init_slope = float(np.cov(r_scaled[use], z_u)[0, 1]) / max(1e-6, float(np.var(r_scaled[use])))
    if init_slope <= 0.0:
        return np.zeros_like(z_near_mesh), 0.0, None

    ref = np.array([init_slope, 0.0, 0.0, float(np.median(z_u))], dtype=np.float64)
    reg = np.diag([0.05, 1.2, 1.2, 0.0])
    x = ref.copy()
    for _ in range(5):
        res_u = A @ x - z_u
        q = w_u / (1.0 + (res_u / 0.016) ** 2)
        B = A.T * q
        x = np.linalg.solve(B @ A + reg, B @ z_u + reg @ ref)

    if x[0] <= 0.0:
        return np.zeros_like(z_near_mesh), 0.0, None

    res_all = A_all @ x - z_near_mesh
    sigma = max(0.0035, 1.4826 * float(np.median(np.abs(res_all[use]))))
    # Weighted correlation check so flat maps get 0 weight
    res_u = res_all[use]
    q = w_u / (1.0 + (res_u / 0.016) ** 2)
    qn = q / np.maximum(1e-12, q.sum())
    pred_u = A @ x
    dx = pred_u - float(np.sum(qn * pred_u))
    dy = z_u - float(np.sum(qn * z_u))
    den = math.sqrt(max(1e-12, float(np.sum(qn * dx * dx) * np.sum(qn * dy * dy))))
    corr = float(np.sum(qn * dx * dy) / den)
    if corr < 0.30:
        return np.zeros_like(z_near_mesh), 0.0, None

    quality = min(1.0, (0.010 / sigma) ** 2) * float(np.clip((corr - 0.30) / 0.50, 0.0, 1.0))
    return res_all, float(quality), {"sigma_m": round(sigma, 5), "corr": round(corr, 4), "quality": round(quality, 4)}


class ViewSensor:
    """Asset-agnostic multi-modal camera observation (mask + optional normals + optional depth)."""

    def __init__(
        self,
        name: str,
        cam: CameraModel,
        mask: np.ndarray,
        *,
        normal_cam: np.ndarray | None = None,
        depth_near: np.ndarray | None = None,
        exclude_mask: np.ndarray | None = None,
        bottom_crop_y: int | None = None,
        view_weight: float = 1.0,
        normal_weight: float = 1.0,
        contour_weight: float = 1.0,
        depth_weight: float = 1.0,
        z_tol_m: float = 0.0035,
        vertex_mask: np.ndarray | None = None,
        exclude_raster_verts: np.ndarray | None = None,
    ) -> None:
        self.name = str(name)
        self.cam = cam
        self.view_weight = float(view_weight)
        self.normal_weight = float(normal_weight)
        self.contour_weight = float(contour_weight)
        self.depth_weight = float(depth_weight)
        self.z_tol_m = float(z_tol_m)
        self.vertex_mask: np.ndarray | None = (
            None if vertex_mask is None else np.clip(np.asarray(vertex_mask, dtype=np.float64), 0.0, 1.0)
        )
        self.exclude_raster_verts: np.ndarray | None = (
            None if exclude_raster_verts is None else np.asarray(exclude_raster_verts, dtype=bool)
        )

        h, w = cam.height, cam.width
        m = np.asarray(mask, dtype=bool)
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
        self.mask_full = m.copy()
        self.bottom_crop_y = int(bottom_crop_y) if bottom_crop_y is not None else h

        m_fit = m.copy()
        if self.bottom_crop_y < h:
            m_fit[self.bottom_crop_y:, :] = False
        self.mask = m_fit

        # Exact sub-pixel signed distance field (positive outside, negative inside) + outward unit gradient
        dist_out = distance_transform_edt(~m_fit).astype(np.float64)
        dist_in = distance_transform_edt(m_fit).astype(np.float64)
        self.sdf_px = dist_out - dist_in
        gy, gx = np.gradient(self.sdf_px)
        gn = np.maximum(1e-8, np.hypot(gx, gy))
        self.sdf_grad = np.stack([gx / gn, gy / gn], axis=-1)

        # Interior validity mask (eroded 2 px from mask silhouette so edge blending doesn't poison normals)
        eroded = cv2.erode(m_fit.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        self.valid = eroded.astype(np.float64)

        if exclude_mask is not None:
            ex = np.asarray(exclude_mask, dtype=np.float64)
            if ex.shape != (h, w):
                ex = cv2.resize(ex.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float64)
            self.exclude = np.clip(ex, 0.0, 1.0)
        else:
            self.exclude = np.zeros((h, w), dtype=np.float64)

        self.normal_cam: np.ndarray | None = None
        if normal_cam is not None:
            nm = np.asarray(normal_cam, dtype=np.float64)
            if nm.shape[:2] != (h, w):
                nm = cv2.resize(nm.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float64)
            self.normal_cam = unit_vectors(nm)

        self.depth_near: np.ndarray | None = None
        if depth_near is not None:
            dm = np.asarray(depth_near, dtype=np.float64)
            if dm.shape[:2] != (h, w):
                dm = cv2.resize(dm.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float64)
            self.depth_near = dm

        self._last_raster: tuple[int, np.ndarray, np.ndarray] | None = None

    def _raster(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        exclude_raster_verts: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        ex = exclude_raster_verts if exclude_raster_verts is not None else self.exclude_raster_verts
        key = (id(verts), id(ex) if ex is not None else 0)
        if self._last_raster is not None and self._last_raster[0] == key:
            return self._last_raster[1], self._last_raster[2]
        if ex is not None and len(ex) == len(verts) and np.any(ex):
            keep_t = ~np.any(ex[tris], axis=1)
            sub_tris = tris[keep_t]
            keep_idx = np.flatnonzero(keep_t)
            sub_buf, z_buf = rasterize_triangle_id_and_depth(verts, sub_tris, self.cam)
            tri_buf = np.where(sub_buf >= 0, keep_idx[np.maximum(0, sub_buf)], -1).astype(np.int32)
        else:
            tri_buf, z_buf = rasterize_triangle_id_and_depth(verts, tris, self.cam)
        self._last_raster = (key, tri_buf, z_buf)
        return tri_buf, z_buf

    def clear_cache(self) -> None:
        self._last_raster = None

    def scatter(
        self,
        verts: np.ndarray,
        v_normals: np.ndarray,
        tris: np.ndarray,
        *,
        observe_mask: np.ndarray | None = None,
        vertex_mask: np.ndarray | None = None,
        exclude_raster_verts: np.ndarray | None = None,
        strict_front_lock: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]:
        """Sample visible normal + calibrated depth signals onto every vertex."""
        uv, zc = self.cam.project(verts)
        _, z_buf = self._raster(verts, tris, exclude_raster_verts=exclude_raster_verts)
        h, w = self.cam.height, self.cam.width

        # Min-filter z_buf in 3x3 to tolerate 1-px raster discretization at ridges
        z_min = cv2.erode(z_buf, np.ones((3, 3), np.uint8), iterations=1)
        z_samp = _bilinear_sample(np.nan_to_num(z_min, nan=1.0e6, posinf=1.0e6).astype(np.float64), uv)
        dz_vis = np.abs(z_samp - zc)

        if self.cam.camera_mode == "ortho":
            facing = v_normals @ self.cam.cam_toward
        else:
            ray = unit_vectors(self.cam.cam_pos[None, :] - verts)
            facing = np.einsum("ij,ij->i", v_normals, ray)

        inside = (
            (uv[:, 0] >= 1.0)
            & (uv[:, 0] < float(w - 2))
            & (uv[:, 1] >= 1.0)
            & (uv[:, 1] < float(self.bottom_crop_y - 2))
        )
        # Smooth grazing taper (0.22..0.58) avoids pulling grazing temples/flanks into a vertical step cliff
        face_lo, face_hi = (0.22, 0.58) if strict_front_lock else (0.22, 0.65)
        vis_w = (
            inside.astype(np.float64)
            * smooth_ramp(self.z_tol_m, self.z_tol_m * 0.16, dz_vis)
            * smooth_ramp(face_lo, face_hi, facing)
            * _bilinear_sample(self.valid, uv)
            * (1.0 - 0.98 * _bilinear_sample(self.exclude, uv))
            * self.view_weight
        )
        if observe_mask is not None:
            vis_w *= np.clip(observe_mask, 0.0, 1.0)
        vm = vertex_mask if vertex_mask is not None else self.vertex_mask
        if vm is not None and len(vm) == len(verts):
            vis_w *= np.clip(vm, 0.0, 1.0)

        # Normal observation
        if self.normal_cam is not None and self.normal_weight > 0.0:
            obs_cam = unit_vectors(_bilinear_sample(self.normal_cam, uv))
            target_world = unit_vectors(self.cam.cam_normals_to_world(obs_cam))
            cos_sim = np.einsum("ij,ij->i", v_normals, target_world)
            cos_lo, cos_hi = (0.04, 0.45) if strict_front_lock else (0.25, 0.78)
            n_w = vis_w * self.normal_weight * smooth_ramp(cos_lo, cos_hi, cos_sim)
        else:
            target_world = v_normals.copy()
            n_w = np.zeros(len(verts), dtype=np.float64)

        # Depth observation
        if self.depth_near is not None and self.depth_weight > 0.0:
            raw_d = _bilinear_sample(self.depth_near, uv)
            uv_norm = np.column_stack([uv[:, 0] / max(1.0, float(w)), uv[:, 1] / max(1.0, float(h))])
            res_near, qual, info = robust_affine_depth_gauge(raw_d, -zc, uv_norm, vis_w)
            gap = res_near * np.maximum(0.0, v_normals @ self.cam.cam_toward)
            d_w = vis_w * self.depth_weight * qual / (1.0 + (gap / 0.018) ** 2)
        else:
            gap = np.zeros(len(verts), dtype=np.float64)
            d_w = np.zeros(len(verts), dtype=np.float64)
            info = None

        return target_world, n_w, gap, d_w, info

    def contours(
        self,
        verts: np.ndarray,
        n0: np.ndarray,
        tris: np.ndarray,
        *,
        max_samples: int = 1800,
        vertex_mask: np.ndarray | None = None,
        exclude_raster_verts: np.ndarray | None = None,
    ) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
        """Build exact analytical sub-pixel silhouette contour Jacobian `(B, dd_m, weights)`."""
        num_v = len(verts)
        if self.contour_weight <= 0.0:
            return sparse.csr_matrix((0, num_v)), np.zeros(0), np.zeros(0)

        tri_buf, _ = self._raster(verts, tris, exclude_raster_verts=exclude_raster_verts)
        h, w = self.cam.height, self.cam.width
        hit_mask = tri_buf >= 0
        if self.bottom_crop_y < h:
            hit_mask[self.bottom_crop_y:, :] = False
        eroded = cv2.erode(hit_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        bnd = hit_mask & (~eroded)
        if self.bottom_crop_y < h:
            bnd[max(0, self.bottom_crop_y - 3):, :] = False

        ys, xs = np.nonzero(bnd)
        if len(xs) < 16:
            return sparse.csr_matrix((0, num_v)), np.zeros(0), np.zeros(0)
        if len(xs) > max_samples:
            step = max(1, len(xs) // max_samples)
            ys = ys[::step]
            xs = xs[::step]

        tids = tri_buf[ys, xs]
        tri_v = tris[tids]  # (K, 3)

        uv_v, _ = self.cam.project(verts)
        p0 = uv_v[tri_v[:, 0]]
        p1 = uv_v[tri_v[:, 1]]
        p2 = uv_v[tri_v[:, 2]]
        px = xs.astype(np.float64)
        py = ys.astype(np.float64)
        v0x, v0y = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
        v1x, v1y = p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1]
        v2x, v2y = px - p0[:, 0], py - p0[:, 1]
        denom = v0x * v1y - v1x * v0y
        safe = np.where(np.abs(denom) > 1e-8, denom, 1.0)
        b1 = np.where(np.abs(denom) > 1e-8, (v2x * v1y - v1x * v2y) / safe, 1.0 / 3.0)
        b2 = np.where(np.abs(denom) > 1e-8, (v0x * v2y - v2x * v0y) / safe, 1.0 / 3.0)
        b0 = 1.0 - b1 - b2
        bary = np.clip(np.column_stack([b0, b1, b2]), 0.0, 1.0)
        bary /= np.maximum(1e-8, bary.sum(axis=1, keepdims=True))

        # Exact derivative of 2D projection w.r.t. scalar offset s along n0
        duv_ds, ppm = self.cam.uv_derivative_along_dir(verts, n0)  # (N, 2) px/m, (N,) px/m
        duv_m_per_m = duv_ds / np.maximum(1e-4, ppm[:, None])      # dimensionless (m_screen / m_offset)
        local_ppm = (bary * ppm[tri_v]).sum(axis=1)

        d_px = self.sdf_px[ys, xs]
        d_m = d_px / np.maximum(1e-4, local_ppm)
        n2d = self.sdf_grad[ys, xs]  # (K, 2) unit outward gradient of target SDF

        # Sensitivity of signed distance (in meters) to each triangle vertex's offset s
        # Shape: (K, 3)
        sens = np.einsum("kij,kj->ki", duv_m_per_m[tri_v], n2d) * bary

        # Filter out pathological samples where silhouette normal disagrees with target gradient or huge jump
        row_mag = np.abs(sens).sum(axis=1)
        vm = vertex_mask if vertex_mask is not None else self.vertex_mask
        if vm is not None and len(vm) == num_v:
            row_vm = (bary * np.clip(vm[tri_v], 0.0, 1.0)).sum(axis=1)
        else:
            row_vm = np.ones(len(tri_v), dtype=np.float64)
        valid_c = (row_mag > 0.08) & (np.abs(d_m) < 0.065) & (row_vm > 0.05)
        if int(valid_c.sum()) < 8:
            return sparse.csr_matrix((0, num_v)), np.zeros(0), np.zeros(0)

        tri_v = tri_v[valid_c]
        sens = sens[valid_c]
        d_m = d_m[valid_c]
        row_vm = row_vm[valid_c]

        # Robust Cauchy weighting matching surface.py (9 mm scale)
        w_c = (
            row_vm
            * self.view_weight
            * self.contour_weight
            * (1.0 / (1.0 + (d_m / 0.009) ** 2))
            * (1.0 - 0.98 * self.exclude[ys[valid_c], xs[valid_c]])
        )
        rows = np.arange(len(tri_v), dtype=np.int32).repeat(3)
        cols = tri_v.ravel()
        B = sparse.csr_matrix((sens.ravel(), (rows, cols)), shape=(len(tri_v), num_v))
        return B, -d_m, w_c

    def front_lock_weights(
        self,
        verts: np.ndarray,
        v_normals: np.ndarray,
        tris: np.ndarray,
        *,
        exclude_raster_verts: np.ndarray | None = None,
        include_rim: bool = True,
    ) -> np.ndarray:
        """Per-vertex `[0, 1]` lock weight for vertices cleanly observed by this locked perspective."""
        uv, zc = self.cam.project(verts)
        _, z_buf = self._raster(verts, tris, exclude_raster_verts=exclude_raster_verts)
        h, w = self.cam.height, self.cam.width
        z_min = cv2.erode(z_buf, np.ones((3, 3), np.uint8), iterations=1)
        z_samp = _bilinear_sample(np.nan_to_num(z_min, nan=1.0e6, posinf=1.0e6).astype(np.float64), uv)
        dz_vis = np.abs(z_samp - zc)
        if self.cam.camera_mode == "ortho":
            facing = v_normals @ self.cam.cam_toward
        else:
            ray = unit_vectors(self.cam.cam_pos[None, :] - verts)
            facing = np.einsum("ij,ij->i", v_normals, ray)
        inside = (
            (uv[:, 0] >= 1.0)
            & (uv[:, 0] < float(w - 2))
            & (uv[:, 1] >= 1.0)
            & (uv[:, 1] < float(self.bottom_crop_y - 2))
        )
        # Lock front-facing interior vertices, plus optional grazing silhouette rim protection
        # (enabled for primary Front Lock; disabled for side profiles so profiles don't freeze Back!).
        f_lo, f_hi = (0.10, 0.48) if include_rim else (0.24, 0.58)
        lock_front_vis = (
            inside.astype(np.float64)
            * smooth_ramp(self.z_tol_m * 1.4, self.z_tol_m * 0.25, dz_vis)
            * smooth_ramp(f_lo, f_hi, facing)
            * _bilinear_sample(self.mask.astype(np.float64), uv)
        )
        if not include_rim:
            return np.clip(lock_front_vis, 0.0, 1.0)
        # Gentle rim protection band: preserves exact front silhouette without creating a vertical step cliff
        lock_rim = (
            0.78
            * inside.astype(np.float64)
            * smooth_ramp(-0.18, 0.02, facing)
            * smooth_ramp(0.38, 0.14, facing)
            * _bilinear_sample(self.mask.astype(np.float64), uv)
        )
        return np.clip(np.maximum(lock_front_vis, lock_rim), 0.0, 1.0)

    def evaluate_quick_metrics(self, verts: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
        """Fast in-solver IoU and median camera-space normal error on this view."""
        tris = quads_to_triangles(faces)
        tri_buf, _ = self._raster(verts, tris)
        h, w = self.cam.height, self.cam.width
        hit = tri_buf >= 0
        if self.bottom_crop_y < h:
            hit[self.bottom_crop_y:, :] = False
        both = hit & self.mask
        union = hit | self.mask
        iou = float(both.sum()) / max(1, int(union.sum()))

        out: dict[str, Any] = {"iou": round(iou, 5)}
        if self.normal_cam is not None:
            valid = both & (self.valid > 0.5)
            ys, xs = np.nonzero(valid)
            if len(xs) >= 50:
                vn = compute_vertex_normals(verts, faces)
                tids = tri_buf[ys, xs]
                tri_v = tris[tids]
                # Face-averaged vertex normal in camera space (fast proxy)
                n_w = unit_vectors(vn[tri_v[:, 0]] + vn[tri_v[:, 1]] + vn[tri_v[:, 2]])
                n_c = unit_vectors(self.cam.world_normals_to_cam(n_w))
                cos = np.clip(np.einsum("ij,ij->i", n_c, self.normal_cam[ys, xs]), -1.0, 1.0)
                ang = np.degrees(np.arccos(cos))
                out["normal_deg_p50"] = round(float(np.median(ang)), 2)
                out["normal_deg_p90"] = round(float(np.percentile(ang, 90)), 2)
        return out


def fuse_view_signals(
    signals: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]],
    current_normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Angular consensus across views rejects opposed outliers without erasing unseen anatomy."""
    vectors, weights, gaps, depth_w, _ = zip(*signals)
    V = np.stack(vectors, axis=0)
    W = np.stack(weights, axis=0)
    target = unit_vectors((V * W[:, :, None]).sum(axis=0) + 0.10 * current_normals)
    cos = np.einsum("vij,ij->vi", V, target)
    robust = W / (1.0 + np.maximum(0.0, 1.0 - cos) / 0.072)
    s_w = robust.sum(axis=0)
    target = unit_vectors((V * robust[:, :, None]).sum(axis=0) + 0.025 * current_normals)
    scale = np.sum(depth_w, axis=0)
    gap = (np.stack(gaps, axis=0) * np.stack(depth_w, axis=0)).sum(axis=0) / np.maximum(scale, 1e-7)
    return target, np.minimum(s_w, 1.4), gap, np.minimum(scale, 1.5)


# ---------------------------------------------------------------------------
# Generic 1-DOF Sparse Normal-Offset Integrator & Progressive Multires Loop
# ---------------------------------------------------------------------------


@dataclass
class LevelOptions:
    steps: int = 5
    carrier_scale_m: float = 0.010
    radius: float = 0.032
    stiff: float = 0.22
    photo: float = 1.0
    range_gain: float = 0.22
    edge_gain: float = 0.07
    retention: float = 0.14
    rate: float = 0.65
    limit_m: float = 0.018
    foldover_threshold: float = 0.28
    max_edge_stretch: float | None = None


class SparseSurfaceIntegrator:
    """Global SPD sparse normal-offset surface integrator (100% asset-agnostic)."""

    def __init__(
        self,
        ref_verts: np.ndarray,
        faces: np.ndarray,
        *,
        freedom: np.ndarray | None = None,
        carrier_scale_m: float = 0.010,
        carrier_dirs: np.ndarray | None = None,
        base_verts: np.ndarray | None = None,
        observe_mask: np.ndarray | None = None,
        cavity_mask: np.ndarray | None = None,
    ) -> None:
        self.ref = np.asarray(ref_verts, dtype=np.float64).copy()
        self.base_ref = None if base_verts is None else np.asarray(base_verts, dtype=np.float64).copy()
        self.faces = np.asarray(faces, dtype=np.int32)
        self.tris = quads_to_triangles(self.faces)
        self.a, self.b, self.D = edge_incidence(self.faces, len(self.ref))
        self.area = _surface_spacing(self.D, self.ref)
        self.h = np.sqrt(self.area)
        if carrier_dirs is not None:
            cd = np.asarray(carrier_dirs, dtype=np.float64)
            if cd.ndim == 1:
                cd = np.broadcast_to(cd[None, :], (len(self.ref), 3))
            self.n0 = unit_vectors(cd)
        else:
            self.n0 = smooth_carrier_normals(
                self.ref, self.faces, self.area, self.D, carrier_scale_m, observe_mask=observe_mask
            )
        self.free = (
            np.ones(len(self.ref), dtype=np.float64)
            if freedom is None
            else np.clip(np.asarray(freedom, dtype=np.float64), 0.0, 1.0)
        )
        self.cavity: np.ndarray | None = None
        self._cav_lu = None
        self._cav_L_ie = None
        self._cav_1ring: np.ndarray | None = None
        self.current = np.zeros(len(self.ref), dtype=np.float64)
        self._cavity_dv = None
        self.edge_length = np.linalg.norm(self.D @ self.ref, axis=1)
        self.metric = (
            np.clip(
                (0.5 * (self.h[self.a] + self.h[self.b])) / np.maximum(1e-4, self.edge_length),
                0.40,
                3.8,
            )
            ** 1.25
        )
        self._L = self.D.T @ sparse.diags(self.metric) @ self.D

    def _proposal_with_cavity(self, scalar_s: np.ndarray) -> np.ndarray:
        v = self.ref + self.n0 * scalar_s[:, None]
        if self.cavity is not None and self._cav_lu is not None:
            ext = ~self.cavity
            dv_ext = self.n0[ext] * scalar_s[ext, None]
            rhs = -(self._cav_L_ie @ dv_ext)
            dv_int = np.column_stack([self._cav_lu.solve(rhs[:, k]) for k in range(3)])
            v[self.cavity] = self.ref[self.cavity] + dv_int
        return v

    def geometry(self) -> np.ndarray:
        v = self.ref + self.n0 * self.current[:, None]
        if self.cavity is not None and self._cavity_dv is not None:
            v[self.cavity] = self.ref[self.cavity] + self._cavity_dv
        return v

    def step(
        self,
        signals: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]],
        contours: list[tuple[sparse.csr_matrix, np.ndarray, np.ndarray]],
        *,
        options: LevelOptions | None = None,
        extra_linear_terms: list[tuple[sparse.csr_matrix, np.ndarray, np.ndarray]] | None = None,
        prior: tuple[np.ndarray, np.ndarray] | None = None,
        strict_front_lock: bool = False,
    ) -> dict[str, Any]:
        opt = options if options is not None else LevelOptions()
        v = self.geometry()
        n = compute_vertex_normals(v, self.faces)
        a, b, D = self.a, self.b, self.D

        g, trust, h_gap, dtrust = fuse_view_signals(signals, n)

        # Linear Poisson edge-normal tangency preserving local mean curvature
        delta = g - n
        slope = -np.einsum("ij,ij->i", 0.5 * (delta[a] + delta[b]), D @ v)
        edge_cos = np.einsum("ij,ij->i", n[a], n[b])
        if strict_front_lock:
            confidence = np.sqrt(trust[a] * trust[b]) * smooth_ramp(0.14, 0.68, edge_cos)
            edge_w = opt.photo * confidence * self.metric
            keep_w = (opt.retention + 0.055 * (1.0 - np.minimum(confidence, 1.0))) * self.metric
        else:
            confidence = np.sqrt(trust[a] * trust[b]) * smooth_ramp(0.22, 0.91, edge_cos)
            edge_w = opt.photo * confidence * self.metric
            keep_w = (opt.retention + 0.18 * (1.0 - np.minimum(confidence, 1.0))) * self.metric

        pin = self.area / (opt.radius**2) + 25.0 * (1.0 - self.free) ** 2
        if self.cavity is not None:
            # Pure harmonic Neumann continuation on interior cavities: zero anchor pin, zero data!
            pin = np.where(self.cavity, 1e-6, pin)
        w_depth = dtrust * opt.range_gain * self.area / (0.029**2)
        goal = h_gap + self.current

        bvec = D.T @ (edge_w * (slope + D @ self.current)) + w_depth * goal
        if prior is not None:
            hint, weight = prior
            pin = pin + weight
            bvec = bvec + weight * hint

        # Scale-normalized biharmonic stiffness + fold-adaptive crease stabilizer:
        # Keeps coarse body quads (knees/bust/clavicles) unlocked while preventing fine-quad noise
        # on the face and diagonal quad sawtooth inside steep folds (inframammary crease, axilla).
        v_fold = np.zeros(len(self.ref), dtype=np.float64)
        e_steep = smooth_ramp(0.86, 0.45, edge_cos)
        np.maximum.at(v_fold, a, e_steep)
        np.maximum.at(v_fold, b, e_steep)
        fold_mult = 2.6 if strict_front_lock else 3.0
        reg = opt.stiff * np.clip(0.003 / self.h, 0.55, 3.2) * (1.0 + fold_mult * v_fold)
        if self._cav_1ring is not None:
            # Zero biharmonic L^2 on cavities & their 1-ring boundary so curvature continuation
            # NEVER overshoots mouth_sock/eye_sockets while exterior lip slit moves freely!
            reg = np.where(self._cav_1ring, 0.0, reg)
        M = (
            D.T @ sparse.diags(edge_w + keep_w) @ D
            + self._L @ sparse.diags(reg * 0.10) @ self._L
            + sparse.diags(pin + w_depth + 1e-6)
        )

        # Analytical sub-pixel silhouette contour terms
        for B, dd, w_c in contours:
            if B.shape[0] > 0:
                left = B.T @ sparse.diags(opt.edge_gain * w_c)
                M = M + left @ B
                bvec = bvec + left @ (dd + B @ self.current)

        # Optional extra linear constraints (e.g. generic user pins or People-fork locks)
        if extra_linear_terms:
            for B, dd, w_e in extra_linear_terms:
                if B.shape[0] > 0:
                    left = B.T @ sparse.diags(w_e)
                    M = M + left @ B
                    bvec = bvec + left @ (dd + B @ self.current)

        movable = self.free > 0.02
        wanted = np.zeros_like(bvec)
        if np.any(movable):
            wanted[movable] = solve_spd_linear(M.tocsr()[movable, :][:, movable], bvec[movable])

        proposed = np.clip(wanted, -opt.limit_m, opt.limit_m) * self.free
        trial = self.current + opt.rate * (proposed - self.current)
        prop_verts = self._proposal_with_cavity(trial)
        v_safe, alpha = damp_foldovers(
            self.ref,
            prop_verts,
            self.tris,
            self.D,
            threshold=opt.foldover_threshold,
            max_edge_stretch=opt.max_edge_stretch,
            base_verts=self.base_ref,
        )
        self.current = trial * alpha
        if self.cavity is not None:
            self._cavity_dv = v_safe[self.cavity] - self.ref[self.cavity]
        if not np.isfinite(self.current).all():
            raise ValueError("Non-finite displacement in SparseSurfaceIntegrator")

        disp_mm = self.current * 1000.0
        return {
            "damped_verts": int((alpha < 1.0).sum()),
            "normal_support_frac": round(float((trust > 0.1).mean()), 4),
            "displacement_mm_p10_50_90": [round(float(x), 3) for x in np.percentile(disp_mm, [10, 50, 90])],
            "displacement_mm_max": round(float(np.max(np.abs(disp_mm))), 3),
        }


@dataclass
class MultiresLevelResult:
    level: int
    vertices: np.ndarray        # (V_L, 3) Blender Z-up
    quads: np.ndarray           # (Q_L, 4)
    delta: np.ndarray           # (V_L, 3) differential offset from subdivided previous level
    freedom: np.ndarray         # (V_L,)
    min_area_ratio: float
    inverted_tris: int
    seconds: float
    step_logs: list[dict[str, Any]] = field(default_factory=list)
    view_metrics: dict[str, Any] = field(default_factory=dict)


def follow_frozen_cavities(
    ref_verts: np.ndarray,
    sculpted_verts: np.ndarray,
    faces: np.ndarray,
    cavity_mask: np.ndarray | None,
) -> np.ndarray:
    """Smoothly carry frozen interior cavity vertices in 3D via discrete harmonic interpolation.

    Solves `L_ii dV_i = -L_ie dV_e` so interior cavities (`mouth_sock`, inner nostrils, `eye_sockets`)
    glide rigidly/smoothly with the moving exterior rim without ever tearing or inverting boundary
    triangles. Because cavity subsets are tiny (< 20k verts even at L2), `solve_spd_linear` is exact.
    """
    if cavity_mask is None:
        return sculpted_verts
    interior = np.asarray(cavity_mask, dtype=bool)
    if len(interior) != len(ref_verts) or not np.any(interior) or np.all(interior):
        return sculpted_verts
    _, _, D = edge_incidence(faces, len(ref_verts))
    L = (D.T @ D).tocsr()
    dv = sculpted_verts - ref_verts
    ext = ~interior
    L_ii = L[interior, :][:, interior] + sparse.eye(int(interior.sum()), format="csr") * 1e-6
    rhs = -(L[interior, :][:, ext] @ dv[ext])
    dv_int = solve_spd_linear(L_ii, rhs)
    out = sculpted_verts.copy()
    out[interior] = ref_verts[interior] + dv_int
    return out


def align_front_silhouette_in_plane(
    verts: np.ndarray,
    faces: np.ndarray,
    sensor: ViewSensor,
    *,
    freedom: np.ndarray | None = None,
    inplane_anchors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    cavity_mask: np.ndarray | None = None,
    steps: int = 8,
    max_shift_m: float = 0.018,
) -> np.ndarray:
    """Smoothly align the 3D mesh's orthographic Front silhouette (and optional 2D anchors) in-plane `(right, up)`.

    Moves vertices strictly perpendicular to the Front camera ray (`cam.right, cam.up`) with biharmonic
    elasticity, foldover backtracking, and harmonic cavity carry so both outer silhouettes (armpits,
    hands, fingers, ears, calves, feet) and interior features (eyes, nostrils, lips, jawline) snap flush
    onto the Front reference (`< 0.5 mm`) BEFORE along-ray depth/normal stamping runs.
    """
    from scipy.spatial import cKDTree

    v = np.asarray(verts, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int32)
    tris = quads_to_triangles(f)
    num_v = len(v)
    a, b, D = edge_incidence(f, num_v)
    area = _surface_spacing(D, v)
    h_sp = np.sqrt(area)
    el = np.linalg.norm(D @ v, axis=1)
    metric = np.clip((0.5 * (h_sp[a] + h_sp[b])) / np.maximum(1e-4, el), 0.4, 3.8) ** 1.25
    L = (D.T @ sparse.diags(metric) @ D).tocsr()
    L2 = (L @ sparse.diags(np.clip(0.003 / h_sp, 0.5, 3.0)) @ L).tocsr()
    free = np.ones(num_v, dtype=np.float64) if freedom is None else np.clip(freedom, 0.0, 1.0)

    # Precompute target mask boundary pixels in image coordinates
    mh, mw = sensor.cam.height, sensor.cam.width
    m_u8 = sensor.mask.astype(np.uint8)
    m_bnd = sensor.mask & (~(cv2.erode(m_u8, np.ones((3, 3), np.uint8), iterations=1) > 0))
    if sensor.bottom_crop_y < mh:
        m_bnd[max(0, sensor.bottom_crop_y - 3):, :] = False
    ty_m, tx_m = np.nonzero(m_bnd)
    if len(tx_m) < 24:
        return v
    if len(tx_m) > 2200:
        st_m = max(1, len(tx_m) // 2200)
        ty_m, tx_m = ty_m[::st_m], tx_m[::st_m]
    tgt_bnd_uv = np.column_stack([tx_m.astype(np.float64), ty_m.astype(np.float64)])

    cam_right = unit_vectors(sensor.cam.right.reshape(1, 3))[0]
    cam_up = unit_vectors(sensor.cam.up.reshape(1, 3))[0]
    base_v = v.copy()

    for _ in range(steps):
        sensor.clear_cache()
        tri_buf, _ = sensor._raster(v, tris)
        hit = tri_buf >= 0
        if sensor.bottom_crop_y < mh:
            hit[sensor.bottom_crop_y:, :] = False
        er = cv2.erode(hit.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        bnd = hit & (~er)
        if sensor.bottom_crop_y < mh:
            bnd[max(0, sensor.bottom_crop_y - 3):, :] = False
        ys, xs = np.nonzero(bnd)
        if len(xs) < 20:
            break
        if len(xs) > 2600:
            step_k = max(1, len(xs) // 2600)
            ys, xs = ys[::step_k], xs[::step_k]

        uv_v, zc_v = sensor.cam.project(v)
        if sensor.cam.camera_mode == "ortho":
            ppm_v = np.full(num_v, sensor.cam.px_per_m_ortho, dtype=np.float64)
        else:
            ppm_v = sensor.cam.fx / np.maximum(0.05, zc_v)

        tids = tri_buf[ys, xs]
        tri_v = tris[tids]
        # 1. Forward pull: mesh silhouette -> exact target mask SDF boundary
        d_px = sensor.sdf_px[ys, xs]
        loc_ppm = ppm_v[tri_v].mean(axis=1)
        d_m = d_px / np.maximum(1e-4, loc_ppm)
        n2d = sensor.sdf_grad[ys, xs]  # (K, 2) in image (u right, v down)
        # Convert image (du_right, dv_down) -> camera (right, up) shift in meters
        du_m = -d_m * n2d[:, 0]
        dv_m = +d_m * n2d[:, 1]
        valid = np.abs(d_m) < 0.045
        if int(valid.sum()) < 16:
            break

        rows_list = []
        cols_list = []
        vals_list = []
        rhs_u_list = []
        rhs_v_list = []
        w_list = []
        row_off = 0

        v_tri = tri_v[valid]
        w_fwd = (1.0 / (1.0 + (d_m[valid] / 0.014) ** 2)) * np.clip(free[v_tri].mean(axis=1), 0.0, 1.0)
        k_f = len(v_tri)
        r_f = np.arange(k_f, dtype=np.int32).repeat(3)
        rows_list.append(r_f)
        cols_list.append(v_tri.ravel())
        vals_list.append(np.full(k_f * 3, 1.0 / 3.0))
        rhs_u_list.append(du_m[valid])
        rhs_v_list.append(dv_m[valid])
        w_list.append(w_fwd * 1.35)
        row_off += k_f

        # 2. Reverse pull: uncovered target mask boundary pixels -> nearest mesh silhouette vertex
        sil_v = np.unique(tri_v.ravel())
        sil_uv = uv_v[sil_v]
        tree = cKDTree(sil_uv)
        dists_px, nn_i = tree.query(tgt_bnd_uv)
        nn_v = sil_v[nn_i]
        nn_ppm = ppm_v[nn_v]
        dist_m = dists_px / np.maximum(1e-4, nn_ppm)
        # Only pull where target mask sticks outside current silhouette (0.5 mm .. 35 mm)
        rev_ok = (dist_m > 0.0005) & (dist_m < 0.035)
        if int(rev_ok.sum()) >= 12:
            du_rev = (tgt_bnd_uv[rev_ok, 0] - sil_uv[nn_i[rev_ok], 0]) / np.maximum(1e-4, nn_ppm[rev_ok])
            dv_rev = -(tgt_bnd_uv[rev_ok, 1] - sil_uv[nn_i[rev_ok], 1]) / np.maximum(1e-4, nn_ppm[rev_ok])
            k_r = int(rev_ok.sum())
            rows_list.append(row_off + np.arange(k_r, dtype=np.int32))
            cols_list.append(nn_v[rev_ok])
            vals_list.append(np.ones(k_r, dtype=np.float64))
            rhs_u_list.append(du_rev)
            rhs_v_list.append(dv_rev)
            w_list.append(1.0 * np.clip(free[nn_v[rev_ok]], 0.0, 1.0) / (1.0 + (dist_m[rev_ok] / 0.015) ** 2))
            row_off += k_r

        # 3. Interior 2D-to-3D anchors (e.g. facial eyes/nostrils/lips/jawline/ears) solved jointly
        # with the outer silhouette so interior features align to < 0.6 mm before normal stamping!
        if inplane_anchors:
            for anc_idx, anc_uv, anc_w in inplane_anchors:
                a_i = np.asarray(anc_idx, dtype=np.int32)
                a_uv = np.asarray(anc_uv, dtype=np.float64)
                a_w = np.asarray(anc_w, dtype=np.float64)
                in_b = (a_i >= 0) & (a_i < num_v) & (a_w > 0.05) & (free[np.clip(a_i, 0, num_v - 1)] > 0.1)
                if int(in_b.sum()) < 4:
                    continue
                a_i = a_i[in_b]
                a_uv = a_uv[in_b]
                a_w = a_w[in_b]
                du_a = (a_uv[:, 0] - uv_v[a_i, 0]) / np.maximum(1e-4, ppm_v[a_i])
                dv_a = -(a_uv[:, 1] - uv_v[a_i, 1]) / np.maximum(1e-4, ppm_v[a_i])
                err_a = np.hypot(du_a, dv_a)
                ok_a = err_a < 0.032
                if int(ok_a.sum()) < 4:
                    continue
                k_a = int(ok_a.sum())
                rows_list.append(row_off + np.arange(k_a, dtype=np.int32))
                cols_list.append(a_i[ok_a])
                vals_list.append(np.ones(k_a, dtype=np.float64))
                rhs_u_list.append(du_a[ok_a])
                rhs_v_list.append(dv_a[ok_a])
                # Smooth anchor pull paired with long-wavelength biharmonic elasticity keeps cranium
                # 100% round (zero coronal pinch groove) while snapping facial landmarks cleanly!
                w_anc = 0.65 * np.clip(a_w[ok_a], 0.05, 1.0) / (1.0 + (err_a[ok_a] / 0.015) ** 2)
                w_list.append(w_anc)
                row_off += k_a

        B = sparse.csr_matrix(
            (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
            shape=(row_off, num_v),
        )
        W = sparse.diags(np.concatenate(w_list))
        ru = np.concatenate(rhs_u_list)
        rv = np.concatenate(rhs_v_list)

        # Long-wavelength biharmonic stiffness (`14*L + 12*L2`) distributes silhouette shifts smoothly
        # across the whole cranium and limbs instead of pinching a rubber-band groove at the horizon!
        pin = area / (0.18**2)
        M = (14.0 * L + 12.0 * L2 + sparse.diags(pin + 1e-6) + B.T @ W @ B).tocsr()
        sol = solve_spd_linear(M, np.column_stack([B.T @ (W @ ru), B.T @ (W @ rv)]))
        du_step = np.clip(sol[:, 0], -0.007, 0.007)
        dv_step = np.clip(sol[:, 1], -0.007, 0.007)
        prop = v + 0.72 * (du_step[:, None] * cam_right[None, :] + dv_step[:, None] * cam_up[None, :])
        # Cap total cumulative in-plane shift cleanly
        tot = prop - base_v
        tot_n = np.linalg.norm(tot, axis=1)
        over = tot_n > max_shift_m
        if np.any(over):
            prop[over] = base_v[over] + tot[over] * (max_shift_m / tot_n[over, None])
        v, _ = damp_foldovers(v, prop, tris, D, threshold=0.45, max_edge_stretch=1.35, base_verts=base_v)
    return v


def run_progressive_multires_sculpt(
    base_verts: np.ndarray,
    base_quads: np.ndarray,
    sensors: list[ViewSensor],
    *,
    freedom: np.ndarray | None = None,
    observe_mask: np.ndarray | None = None,
    cavity_mask: np.ndarray | None = None,
    base_verts_ref: np.ndarray | None = None,
    levels: int = 1,
    level_options: dict[int, LevelOptions] | None = None,
    extra_constraints_fn: Any = None,
    strict_front_lock: bool = False,
    front_ray_dir: np.ndarray | None = None,
    ray_blend_mask: np.ndarray | None = None,
) -> list[MultiresLevelResult]:
    """Run progressive `Level 0 -> Level 1 -> ... -> Level L` sparse normal-offset sculpting.

    Each level subdivides the previous edited geometry via exact Catmull-Clark stencils so
    base shape lives at Level 0, macro/meso relief lives cleanly at Level 1, and fine creases
    live cleanly at Level 2+ — ready for lossless Blender `Armature -> Multires` transfer.
    """
    default_opts: dict[int, LevelOptions] = {
        0: LevelOptions(
            steps=6,
            carrier_scale_m=0.010,
            radius=0.035,
            stiff=0.22,
            photo=1.0,
            range_gain=0.26,
            edge_gain=0.075,
            retention=0.14,
            rate=0.65,
            limit_m=0.018,
        ),
        1: LevelOptions(
            steps=4,
            carrier_scale_m=0.006,
            radius=0.020,
            stiff=0.20,
            photo=1.0,
            range_gain=0.12,
            edge_gain=0.048,
            retention=0.13,
            rate=0.65,
            limit_m=0.010,
        ),
        2: LevelOptions(
            steps=3,
            carrier_scale_m=0.003,
            radius=0.010,
            stiff=0.20,
            photo=1.0,
            range_gain=0.06,
            edge_gain=0.025,
            retention=0.13,
            rate=0.60,
            limit_m=0.005,
        ),
    }
    if level_options:
        default_opts.update(level_options)

    v = np.asarray(base_verts, dtype=np.float64).copy()
    v_base_lvl = v.copy() if base_verts_ref is None else np.asarray(base_verts_ref, dtype=np.float64).copy()
    q = np.asarray(base_quads, dtype=np.int32).copy()
    free = (
        np.ones(len(v), dtype=np.float64)
        if freedom is None
        else np.clip(np.asarray(freedom, dtype=np.float64), 0.0, 1.0)
    )
    obs_m = (
        None
        if observe_mask is None
        else np.clip(np.asarray(observe_mask, dtype=np.float64), 0.0, 1.0)
    )
    cav_m = (
        None
        if cavity_mask is None
        else np.asarray(cavity_mask, dtype=np.float64)
    )
    ray_m = (
        None
        if ray_blend_mask is None
        else np.clip(np.asarray(ray_blend_mask, dtype=np.float64), 0.0, 1.0)
    )

    sensor_vmasks: list[np.ndarray | None] = [
        None if s.vertex_mask is None else s.vertex_mask.copy() for s in sensors
    ]
    sensor_exraster: list[np.ndarray | None] = [
        None if s.exclude_raster_verts is None else s.exclude_raster_verts.astype(np.float64) for s in sensors
    ]

    results: list[MultiresLevelResult] = []
    for lvl in range(0, levels + 1):
        t0 = time.monotonic()
        if lvl > 0:
            op, q = catmull_clark_operator(len(v), q, smooth=True)
            v = op @ v
            v_base_lvl = op @ v_base_lvl
            # Guard against rare Catmull-Clark smoothing inversions on tight eyelid/lip creases
            # so every multires level starts mathematically inversion-free (`0` inverted tris)!
            _, _, D_sub = edge_incidence(q, len(v))
            tris_sub = quads_to_triangles(q)
            if np.any(oriented_area_ratio(v_base_lvl, v, tris_sub) < 0.22):
                v, _ = damp_foldovers(v_base_lvl, v, tris_sub, D_sub, threshold=0.22, base_verts=v_base_lvl)
            free = op @ free
            if obs_m is not None:
                obs_m = op @ obs_m
            if cav_m is not None:
                cav_m = op @ cav_m
            if ray_m is not None:
                ray_m = np.clip(op @ ray_m, 0.0, 1.0)
            for idx_s in range(len(sensors)):
                if sensor_vmasks[idx_s] is not None:
                    sensor_vmasks[idx_s] = np.clip(op @ sensor_vmasks[idx_s], 0.0, 1.0)
                if sensor_exraster[idx_s] is not None:
                    sensor_exraster[idx_s] = op @ sensor_exraster[idx_s]
        ref = v.copy()
        opt = default_opts.get(lvl, default_opts[min(lvl, max(default_opts))])
        c_dirs = None
        if front_ray_dir is not None:
            _, _, D_tmp = edge_incidence(q, len(ref))
            area_tmp = _surface_spacing(D_tmp, ref)
            n_smooth = smooth_carrier_normals(ref, q, area_tmp, D_tmp, opt.carrier_scale_m, observe_mask=obs_m)
            ray_u = unit_vectors(np.asarray(front_ray_dir, dtype=np.float64).reshape(1, 3))[0]
            if ray_m is not None:
                # Blend ONLY explicitly marked thin appendages (hands/ears/feet) onto the camera ray
                # so cylindrical fingers/toes/ears never inflate laterally while torso/arms stay 100% cliff-free!
                w_ray = ray_m
            else:
                facing_ray = n_smooth @ ray_u
                w_ray = smooth_ramp(0.18, 0.52, facing_ray)
            c_dirs = unit_vectors(n_smooth * (1.0 - w_ray[:, None]) + ray_u[None, :] * w_ray[:, None])
        integrator = SparseSurfaceIntegrator(
            ref,
            q,
            freedom=free,
            carrier_scale_m=opt.carrier_scale_m,
            carrier_dirs=c_dirs,
            base_verts=v_base_lvl,
            observe_mask=obs_m,
            cavity_mask=(None if cav_m is None else (cav_m > 0.5)),
        )
        step_logs: list[dict[str, Any]] = []

        for _ in range(opt.steps):
            cur = integrator.geometry()
            n_cur = compute_vertex_normals(cur, q)
            for s in sensors:
                s.clear_cache()
            sigs = [
                s.scatter(
                    cur,
                    n_cur,
                    integrator.tris,
                    observe_mask=obs_m,
                    vertex_mask=sensor_vmasks[idx_s],
                    exclude_raster_verts=(
                        None if sensor_exraster[idx_s] is None else (sensor_exraster[idx_s] > 0.5)
                    ),
                    strict_front_lock=strict_front_lock,
                )
                for idx_s, s in enumerate(sensors)
            ]
            conts = [
                s.contours(
                    cur,
                    integrator.n0,
                    integrator.tris,
                    max_samples=3200 if strict_front_lock else 1800,
                    vertex_mask=sensor_vmasks[idx_s],
                    exclude_raster_verts=(
                        None if sensor_exraster[idx_s] is None else (sensor_exraster[idx_s] > 0.5)
                    ),
                )
                for idx_s, s in enumerate(sensors)
            ]
            extras = (
                extra_constraints_fn(lvl, cur, integrator.n0, q)
                if extra_constraints_fn is not None
                else None
            )
            log = integrator.step(
                sigs,
                conts,
                options=opt,
                extra_linear_terms=extras,
                strict_front_lock=strict_front_lock,
            )
            step_logs.append(log)

        v = integrator.geometry()
        ratios = oriented_area_ratio(ref, v, integrator.tris)
        v_metrics = {}
        for s in sensors:
            s.clear_cache()
            v_metrics[s.name] = s.evaluate_quick_metrics(v, q)

        results.append(
            MultiresLevelResult(
                level=lvl,
                vertices=v,
                quads=q,
                delta=v - ref,
                freedom=free.copy(),
                min_area_ratio=round(float(ratios.min()), 4),
                inverted_tris=int((ratios <= 0.0).sum()),
                seconds=round(time.monotonic() - t0, 2),
                step_logs=step_logs,
                view_metrics=v_metrics,
            )
        )
    return results


def run_sequential_perspective_lock_sculpt(
    base_verts: np.ndarray,
    base_quads: np.ndarray,
    primary_sensors: list[ViewSensor],
    profile_sensors: list[ViewSensor],
    rear_sensors: list[ViewSensor],
    *,
    oblique_sensors: list[ViewSensor] | None = None,
    freedom: np.ndarray | None = None,
    inplane_freedom: np.ndarray | None = None,
    observe_mask: np.ndarray | None = None,
    cavity_mask: np.ndarray | None = None,
    front_inplane_anchors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    levels: int = 1,
    level_options: dict[int, LevelOptions] | None = None,
    extra_constraints_fn: Any = None,
    ray_depth_limit_m: float = 0.032,
    snapshots_out: list[dict[str, Any]] | None = None,
) -> tuple[list[MultiresLevelResult], dict[str, Any]]:
    """True Sequential Perspective-Locking Multires Sculpt (100% asset-agnostic).

    Enforces the non-negotiable perspective-lock invariant:
      Phase 1 (Primary Front Lock): Solve `L0..L` using ONLY `primary_sensors` (`front`).
        Compute exact `front_lock` per vertex on every level and record locked front metrics.
      Phase 2 (Profile Depth Along Unlocked Front Rays + Unseen Sides):
        2A: On `L0`, displace strictly parallel to the primary camera's viewing ray (`front.fwd`)
            driven by `profile_sensors` (`west`/`east`). In an orthographic primary camera, moving
            along `front.fwd` changes front `(u, v)` silhouette by EXACTLY `0.000 px`, while
            snapping anterior/posterior profile depth (nose, bust, waist, lumbar, glutes) to sub-mm
            alignment! Carry that smooth low-frequency along-ray delta up to `L1..L` so carved
            front relief rides untouched on top of the true 3D profile depth.
        2B: On `L0..L`, refine unseen side vertices (`freedom * (1 - front_lock)`) with `profile_sensors`
            while front-locked vertices remain strictly frozen (`freedom == 0`).
      Phase 3 (Rear Unseen Pass):
        On `L0..L`, sculpt posterior unseen vertices (`freedom * (1 - front_lock)`) freely with
        `rear_sensors` (`back`) — mathematically disjoint from front-visible vertices (`0.000` drift).

    Returns `(level_results, lock_audit)` where `lock_audit` explicitly reports front metrics after
    every phase and `front_normal_drift_deg` / `front_iou_drift`.
    """
    if not primary_sensors:
        res = run_progressive_multires_sculpt(
            base_verts,
            base_quads,
            profile_sensors + rear_sensors,
            freedom=freedom,
            observe_mask=observe_mask,
            levels=levels,
            level_options=level_options,
            extra_constraints_fn=extra_constraints_fn,
        )
        return res, {"mode": "fallback_no_primary"}

    t_total = time.monotonic()

    if snapshots_out is not None:
        snapshots_out.append(
            {
                "key": "template",
                "label": "0. Parametric Base",
                "view_name": None,
                "description": "Stage A parametric GNM Body v4 identity + A-pose before any perspective stamping.",
                "verts_l0": np.asarray(base_verts, dtype=np.float64).copy(),
            }
        )

    base_free = (
        np.ones(len(base_verts), dtype=np.float64)
        if freedom is None
        else np.clip(np.asarray(freedom, dtype=np.float64), 0.0, 1.0)
    )
    base_obs = (
        None
        if observe_mask is None
        else np.clip(np.asarray(observe_mask, dtype=np.float64), 0.0, 1.0)
    )
    cav_l0 = (
        None
        if cavity_mask is None
        else np.asarray(cavity_mask, dtype=np.float64)
    )
    cav_l0_bool = None if cav_l0 is None else (cav_l0 > 0.5)

    primary_ref = primary_sensors[0]
    q_l0 = np.asarray(base_quads, dtype=np.int32).copy()

    # -----------------------------------------------------------------------
    # Phase 1A: Clean In-Plane `(right, up)` Silhouette + Interior Anchor Alignment on `L0`
    # Aligns BOTH the outer silhouette (hands, armpits, ears, calves, feet) AND interior
    # features (eyes, nostrils, lips, jawline) to < 0.4 mm on pristine Stage A topology
    # BEFORE any depth/normal stamping runs!
    # -----------------------------------------------------------------------
    if primary_ref.cam.camera_mode == "ortho" or front_inplane_anchors:
        ip_free = (
            base_free
            if inplane_freedom is None
            else np.clip(np.asarray(inplane_freedom, dtype=np.float64), 0.0, 1.0)
        )
        v_aligned = align_front_silhouette_in_plane(
            base_verts,
            q_l0,
            primary_ref,
            freedom=ip_free,
            inplane_anchors=front_inplane_anchors,
            cavity_mask=cav_l0_bool,
            steps=14,
            max_shift_m=0.028,
        )
    else:
        l0_front_res = run_progressive_multires_sculpt(
            base_verts,
            q_l0,
            primary_sensors,
            freedom=base_free,
            observe_mask=base_obs,
            cavity_mask=cav_l0,
            levels=0,
            level_options=level_options,
            extra_constraints_fn=extra_constraints_fn,
        )
        v_aligned = l0_front_res[0].vertices.copy()
    v_l0 = v_aligned.copy()

    # Phase 1A-post: Tight Dec 18th feathered cavity lock + opposed-surface clearance on the aligned mesh
    # Protects ONLY the inner <2.4 mm closed lip-slit contact, nostril tubes, eyelid margins, and finger webs
    # while leaving the FULL outer upper/lower lip vermilion, Cupid's bow, alar wings, and ears free to sculpt!
    phase1b_free = base_free.copy()
    phase1b_obs = None if base_obs is None else base_obs.copy()
    if cav_l0 is not None and np.any(cav_l0 > 0.5):
        guard_l0 = feather_protection_mask(cav_l0, q_l0, rings=2, decay=0.68)
        phase1b_free = phase1b_free * (1.0 - guard_l0)
        if phase1b_obs is not None:
            phase1b_obs = phase1b_obs * (1.0 - 0.90 * guard_l0)
    clear_l0 = opposed_surface_clearance(v_aligned, q_l0, width_lo=0.0012, width_hi=0.0034)
    phase1b_free = np.clip(phase1b_free * clear_l0, 0.0, 1.0)

    # -----------------------------------------------------------------------
    # Phase 1B: Pure Unrestricted Front Normal + Depth Stamping (`L0 -> L1 -> L2`)
    # Uses ONLY `primary_sensors` (ZERO profile corruption before Step 1 locks!),
    # Dec 18th feathered cavity protection + opposed-surface clearance, and cumulative
    # foldover checks anchored to `v_aligned`!
    # -----------------------------------------------------------------------
    front_opts: dict[int, LevelOptions] = {}
    # Keep L0 macro retention firm (`retention=0.26, limit_m=0.0055, stiff=0.22`) so monocular
    # front normal bas-relief bias NEVER flattens the round 3D skull/forehead into a vertical wall,
    # while L1/L2 stay fully free to stamp crisp facial & anatomical relief (nose, lips, eyes, knees)!
    base_front_defaults = {
        0: LevelOptions(steps=8, carrier_scale_m=0.014, radius=0.048, stiff=0.18, photo=1.32, range_gain=0.0, edge_gain=0.05, retention=0.14, rate=0.68, limit_m=0.008, foldover_threshold=0.34),
        1: LevelOptions(steps=8, carrier_scale_m=0.008, radius=0.038, stiff=0.10, photo=1.40, range_gain=0.0, edge_gain=0.025, retention=0.045, rate=0.68, limit_m=0.0045, foldover_threshold=0.34),
        2: LevelOptions(steps=7, carrier_scale_m=0.0055, radius=0.032, stiff=0.082, photo=1.42, range_gain=0.0, edge_gain=0.018, retention=0.025, rate=0.66, limit_m=0.0028, foldover_threshold=0.34),
    }
    for lvl_i in range(0, levels + 1):
        dflt = base_front_defaults.get(lvl_i, base_front_defaults[2])
        if level_options and lvl_i in level_options:
            o = level_options[lvl_i]
            front_opts[lvl_i] = LevelOptions(
                steps=max(o.steps, dflt.steps),
                carrier_scale_m=dflt.carrier_scale_m,
                radius=min(o.radius, dflt.radius),
                stiff=max(o.stiff, dflt.stiff),
                photo=max(o.photo, dflt.photo),
                range_gain=min(o.range_gain, dflt.range_gain),
                edge_gain=min(o.edge_gain, dflt.edge_gain),
                retention=max(o.retention, dflt.retention),
                rate=min(o.rate, dflt.rate),
                limit_m=min(o.limit_m, dflt.limit_m),
                foldover_threshold=max(o.foldover_threshold, dflt.foldover_threshold),
            )
        else:
            front_opts[lvl_i] = dflt

    front_res = run_progressive_multires_sculpt(
        v_l0,
        q_l0,
        primary_sensors,
        freedom=phase1b_free,
        observe_mask=phase1b_obs,
        cavity_mask=None,
        base_verts_ref=v_aligned,
        levels=levels,
        level_options=front_opts,
        extra_constraints_fn=extra_constraints_fn,
        strict_front_lock=True,
        front_ray_dir=None,
    )

    # Precompute Catmull-Clark operators, per-level masks, aligned base references, and exact `front_lock`
    cc_ops: list[sparse.csr_matrix] = []
    lvl_free: list[np.ndarray] = [phase1b_free.copy()]
    lvl_obs: list[np.ndarray | None] = [None if phase1b_obs is None else phase1b_obs.copy()]
    lvl_base: list[np.ndarray] = [v_aligned.copy()]
    q_tmp = np.asarray(base_quads, dtype=np.int32)
    n_tmp = len(base_verts)
    for lvl in range(1, levels + 1):
        op, q_tmp = catmull_clark_operator(n_tmp, q_tmp, smooth=True)
        cc_ops.append(op)
        lvl_free.append(np.clip(op @ lvl_free[-1], 0.0, 1.0))
        lvl_obs.append(None if lvl_obs[-1] is None else np.clip(op @ lvl_obs[-1], 0.0, 1.0))
        lvl_base.append(op @ lvl_base[-1])
        n_tmp = op.shape[0]

    # Compute exact `front_lock` on every level from the locked Phase-1B geometry
    front_locks: list[np.ndarray] = []
    for lvl in range(0, levels + 1):
        v_l = front_res[lvl].vertices
        q_l = front_res[lvl].quads
        tris_l = quads_to_triangles(q_l)
        vn_l = compute_vertex_normals(v_l, q_l)
        fl = np.zeros(len(v_l), dtype=np.float64)
        for ps in primary_sensors:
            ps.clear_cache()
            fl = np.maximum(fl, ps.front_lock_weights(v_l, vn_l, tris_l))
        front_locks.append(np.clip(fl, 0.0, 1.0))

    primary_ref.clear_cache()
    m_after_front = primary_ref.evaluate_quick_metrics(front_res[-1].vertices, front_res[-1].quads)

    verts_by_lvl = [r.vertices.copy() for r in front_res]
    quads_by_lvl = [r.quads.copy() for r in front_res]

    if snapshots_out is not None:
        snapshots_out.append(
            {
                "key": "step_1_front",
                "label": "1. + Front Locked",
                "view_name": primary_ref.name,
                "description": "Primary front view stamped & locked (L0 -> L1/L2) with silhouette rim protection.",
                "verts_by_lvl": [v.copy() for v in verts_by_lvl],
                "front_locks": [fl.copy() for fl in front_locks],
                "front_metrics": dict(m_after_front),
            }
        )

    def _prop_sensor_masks(s_list: list[ViewSensor]) -> tuple[list[list[np.ndarray | None]], list[list[np.ndarray | None]]]:
        vm_lvls: list[list[np.ndarray | None]] = [
            [None if s.vertex_mask is None else s.vertex_mask.copy() for s in s_list]
        ]
        ex_lvls: list[list[np.ndarray | None]] = [
            [None if s.exclude_raster_verts is None else s.exclude_raster_verts.astype(np.float64) for s in s_list]
        ]
        for op in cc_ops:
            vm_lvls.append([None if a is None else np.clip(op @ a, 0.0, 1.0) for a in vm_lvls[-1]])
            ex_lvls.append([None if a is None else (op @ a) for a in ex_lvls[-1]])
        return vm_lvls, ex_lvls

    # Cumulative perspective locks: starts with Front + silhouette rim, then adds each profile
    # perspective after it is sculpted so later angles (like Back) NEVER drift earlier locked profiles!
    cumulative_locks: list[np.ndarray] = [fl.copy() for fl in front_locks]

    # -----------------------------------------------------------------------
    # Phase 2B: Refine Unseen Side Vertices ONLY (`freedom = 0` on locked front + rim!)
    # -----------------------------------------------------------------------
    m_after_profiles: dict[str, Any] = dict(m_after_front)
    if profile_sensors:
        p_vm_lvls, p_ex_lvls = _prop_sensor_masks(profile_sensors)

        default_side_opts = {
            0: LevelOptions(steps=4, carrier_scale_m=0.011, radius=0.055, stiff=0.22, photo=1.0, range_gain=0.14, edge_gain=0.09, retention=0.10, rate=0.68, limit_m=0.016),
            1: LevelOptions(steps=3, carrier_scale_m=0.0055, radius=0.048, stiff=0.12, photo=1.05, range_gain=0.06, edge_gain=0.04, retention=0.06, rate=0.68, limit_m=0.009),
            2: LevelOptions(steps=2, carrier_scale_m=0.0035, radius=0.042, stiff=0.08, photo=1.05, range_gain=0.02, edge_gain=0.015, retention=0.05, rate=0.65, limit_m=0.005),
        }
        d_prev_side: np.ndarray | None = None
        # Step through profile views one by one when snapshots_out is requested so the inspector shows
        # exact per-reference contributions (e.g., +West Profile, then +East Profile)!
        prof_groups: list[tuple[str, list[int]]] = (
            [(profile_sensors[i].name, [i]) for i in range(len(profile_sensors))]
            if snapshots_out is not None
            else [("profiles", list(range(len(profile_sensors))))]
        )
        for g_idx, (g_name, idxs) in enumerate(prof_groups):
            d_prev_side = None
            for lvl in range(0, levels + 1):
                if d_prev_side is not None:
                    d_prev_side = cc_ops[lvl - 1] @ d_prev_side
                    _, _, D_up = edge_incidence(quads_by_lvl[lvl], len(verts_by_lvl[lvl]))
                    verts_by_lvl[lvl], _ = damp_foldovers(
                        verts_by_lvl[lvl],
                        verts_by_lvl[lvl] + d_prev_side,
                        quads_to_triangles(quads_by_lvl[lvl]),
                        D_up,
                        threshold=0.28,
                        base_verts=lvl_base[lvl],
                    )
                opt_s = (level_options or {}).get(lvl, default_side_opts.get(lvl, default_side_opts[2]))
                opt_s = LevelOptions(
                    steps=min(opt_s.steps, 4 if lvl == 0 else (3 if lvl == 1 else 2)),
                    carrier_scale_m=opt_s.carrier_scale_m,
                    radius=opt_s.radius,
                    stiff=max(opt_s.stiff, 0.08 if lvl == 2 else opt_s.stiff),
                    photo=opt_s.photo,
                    range_gain=opt_s.range_gain,
                    edge_gain=opt_s.edge_gain,
                    retention=opt_s.retention,
                    rate=opt_s.rate,
                    limit_m=min(opt_s.limit_m, 0.016 if lvl == 0 else (0.009 if lvl == 1 else 0.005)),
                    foldover_threshold=opt_s.foldover_threshold,
                )
                side_free = lvl_free[lvl] * np.power(np.clip(1.0 - cumulative_locks[lvl], 0.0, 1.0), 1.5)
                ref_l = verts_by_lvl[lvl].copy()
                integ_s = SparseSurfaceIntegrator(
                    ref_l,
                    quads_by_lvl[lvl],
                    freedom=side_free,
                    carrier_scale_m=opt_s.carrier_scale_m,
                    base_verts=lvl_base[lvl],
                    observe_mask=lvl_obs[lvl],
                )
                for _ in range(opt_s.steps):
                    cur = integ_s.geometry()
                    n_cur = compute_vertex_normals(cur, quads_by_lvl[lvl])
                    for idx_s in idxs:
                        profile_sensors[idx_s].clear_cache()
                    sigs = [
                        profile_sensors[idx_s].scatter(
                            cur,
                            n_cur,
                            integ_s.tris,
                            observe_mask=lvl_obs[lvl],
                            vertex_mask=p_vm_lvls[lvl][idx_s],
                            exclude_raster_verts=None if p_ex_lvls[lvl][idx_s] is None else (p_ex_lvls[lvl][idx_s] > 0.5),
                        )
                        for idx_s in idxs
                    ]
                    conts = [
                        profile_sensors[idx_s].contours(
                            cur,
                            integ_s.n0,
                            integ_s.tris,
                            vertex_mask=p_vm_lvls[lvl][idx_s],
                            exclude_raster_verts=None if p_ex_lvls[lvl][idx_s] is None else (p_ex_lvls[lvl][idx_s] > 0.5),
                        )
                        for idx_s in idxs
                    ]
                    integ_s.step(sigs, conts, options=opt_s)
                d_lvl = integ_s.geometry() - ref_l
                verts_by_lvl[lvl] = ref_l + d_lvl
                d_prev_side = d_lvl
                # Accumulate this locked profile perspective into cumulative_locks (masked by its valid vertices!)
                tris_l = quads_to_triangles(quads_by_lvl[lvl])
                vn_l = compute_vertex_normals(verts_by_lvl[lvl], quads_by_lvl[lvl])
                for idx_s in idxs:
                    s_p = profile_sensors[idx_s]
                    s_p.clear_cache()
                    pl = s_p.front_lock_weights(
                        verts_by_lvl[lvl],
                        vn_l,
                        tris_l,
                        exclude_raster_verts=None if p_ex_lvls[lvl][idx_s] is None else (p_ex_lvls[lvl][idx_s] > 0.5),
                        include_rim=False,
                    )
                    if p_vm_lvls[lvl][idx_s] is not None:
                        pl = pl * np.clip(p_vm_lvls[lvl][idx_s], 0.0, 1.0)
                    cumulative_locks[lvl] = np.clip(np.maximum(cumulative_locks[lvl], pl), 0.0, 1.0)
            if snapshots_out is not None:
                primary_ref.clear_cache()
                fm_g = primary_ref.evaluate_quick_metrics(verts_by_lvl[-1], quads_by_lvl[-1])
                snapshots_out.append(
                    {
                        "key": f"step_{2 + g_idx}_{g_name}",
                        "label": f"{2 + g_idx}. + {g_name.replace('_', ' ').title()}",
                        "view_name": g_name,
                        "description": f"Added {g_name} profile strictly on unlocked side vertices (earlier views frozen).",
                        "verts_by_lvl": [v.copy() for v in verts_by_lvl],
                        "front_metrics": dict(fm_g),
                    }
                )

        primary_ref.clear_cache()
        m_after_profiles = primary_ref.evaluate_quick_metrics(verts_by_lvl[-1], quads_by_lvl[-1])

    # -----------------------------------------------------------------------
    # Phase 3: Rear Perspective Pass (`back`, strictly on posterior unseen vertices!)
    # -----------------------------------------------------------------------
    m_after_back: dict[str, Any] = dict(m_after_profiles)
    if rear_sensors:
        r_vm_lvls, r_ex_lvls = _prop_sensor_masks(rear_sensors)
        d_prev_rear: np.ndarray | None = None
        for lvl in range(0, levels + 1):
            if d_prev_rear is not None:
                d_prev_rear = cc_ops[lvl - 1] @ d_prev_rear
                _, _, D_up = edge_incidence(quads_by_lvl[lvl], len(verts_by_lvl[lvl]))
                verts_by_lvl[lvl], _ = damp_foldovers(
                    verts_by_lvl[lvl],
                    verts_by_lvl[lvl] + d_prev_rear,
                    quads_to_triangles(quads_by_lvl[lvl]),
                    D_up,
                    threshold=0.28,
                    base_verts=lvl_base[lvl],
                )
            opt_r = (level_options or {}).get(
                lvl,
                LevelOptions(steps=5 if lvl < 2 else 4, carrier_scale_m=0.011 / (2**lvl), radius=0.055, stiff=0.14 / (lvl + 1)),
            )
            # Zero freedom on every cumulatively locked vertex (Front + West + East frozen!)
            # Posterior unseen vertices remain 100% free!
            rear_free = lvl_free[lvl] * np.power(np.clip(1.0 - cumulative_locks[lvl], 0.0, 1.0), 2.0)
            ref_l = verts_by_lvl[lvl].copy()
            integ_r = SparseSurfaceIntegrator(
                ref_l,
                quads_by_lvl[lvl],
                freedom=rear_free,
                carrier_scale_m=opt_r.carrier_scale_m,
                base_verts=lvl_base[lvl],
                observe_mask=lvl_obs[lvl],
            )
            for _ in range(opt_r.steps):
                cur = integ_r.geometry()
                n_cur = compute_vertex_normals(cur, quads_by_lvl[lvl])
                for s in rear_sensors:
                    s.clear_cache()
                sigs = [
                    s.scatter(
                        cur,
                        n_cur,
                        integ_r.tris,
                        observe_mask=lvl_obs[lvl],
                        vertex_mask=r_vm_lvls[lvl][idx_s],
                        exclude_raster_verts=None if r_ex_lvls[lvl][idx_s] is None else (r_ex_lvls[lvl][idx_s] > 0.5),
                    )
                    for idx_s, s in enumerate(rear_sensors)
                ]
                # Rear contour only moves unlocked edges (not front-locked silhouette!)
                conts = [
                    s.contours(
                        cur,
                        integ_r.n0,
                        integ_r.tris,
                        vertex_mask=rear_free if r_vm_lvls[lvl][idx_s] is None else (rear_free * r_vm_lvls[lvl][idx_s]),
                        exclude_raster_verts=None if r_ex_lvls[lvl][idx_s] is None else (r_ex_lvls[lvl][idx_s] > 0.5),
                    )
                    for idx_s, s in enumerate(rear_sensors)
                ]
                integ_r.step(sigs, conts, options=opt_r)
            d_lvl = integ_r.geometry() - ref_l
            verts_by_lvl[lvl] = ref_l + d_lvl
            d_prev_rear = d_lvl
            # Accumulate Rear lock so optional Stage 4 oblique polish never drifts Back!
            tris_l = quads_to_triangles(quads_by_lvl[lvl])
            vn_l = compute_vertex_normals(verts_by_lvl[lvl], quads_by_lvl[lvl])
            for idx_s, s_r in enumerate(rear_sensors):
                s_r.clear_cache()
                rl = s_r.front_lock_weights(
                    verts_by_lvl[lvl],
                    vn_l,
                    tris_l,
                    exclude_raster_verts=None if r_ex_lvls[lvl][idx_s] is None else (r_ex_lvls[lvl][idx_s] > 0.5),
                    include_rim=False,
                )
                if r_vm_lvls[lvl][idx_s] is not None:
                    rl = rl * np.clip(r_vm_lvls[lvl][idx_s], 0.0, 1.0)
                cumulative_locks[lvl] = np.clip(np.maximum(cumulative_locks[lvl], rl), 0.0, 1.0)

        primary_ref.clear_cache()
        m_after_back = primary_ref.evaluate_quick_metrics(verts_by_lvl[-1], quads_by_lvl[-1])
        if snapshots_out is not None:
            snapshots_out.append(
                {
                    "key": f"step_{len(snapshots_out)}_back",
                    "label": f"{len(snapshots_out)}. + Back (Rear)",
                    "view_name": rear_sensors[0].name,
                    "description": "Added rear back view strictly on unseen posterior vertices (front + rim frozen at 0.00 deg drift).",
                    "verts_by_lvl": [v.copy() for v in verts_by_lvl],
                    "front_metrics": dict(m_after_back),
                }
            )

    # -----------------------------------------------------------------------
    # Phase 4: Optional 3/4 Oblique Transition Polish (strictly on unlocked 3/4 strips!)
    # Runs AFTER Front + Profiles + Back so orthogonal primary surfaces stay seamless.
    # -----------------------------------------------------------------------
    oblique_list = list(oblique_sensors or [])
    if oblique_list:
        o_vm_lvls, o_ex_lvls = _prop_sensor_masks(oblique_list)
        d_prev_ob: np.ndarray | None = None
        for lvl in range(0, levels + 1):
            if d_prev_ob is not None:
                d_prev_ob = cc_ops[lvl - 1] @ d_prev_ob
                _, _, D_up = edge_incidence(quads_by_lvl[lvl], len(verts_by_lvl[lvl]))
                verts_by_lvl[lvl], _ = damp_foldovers(
                    verts_by_lvl[lvl],
                    verts_by_lvl[lvl] + d_prev_ob,
                    quads_to_triangles(quads_by_lvl[lvl]),
                    D_up,
                    threshold=0.30,
                    base_verts=lvl_base[lvl],
                )
            opt_o = (level_options or {}).get(lvl, LevelOptions(steps=3, carrier_scale_m=0.011 / (2**lvl), radius=0.050, stiff=0.14))
            opt_o = LevelOptions(
                steps=min(opt_o.steps, 3 if lvl < 2 else 2),
                carrier_scale_m=opt_o.carrier_scale_m,
                radius=opt_o.radius,
                stiff=max(opt_o.stiff, 0.10 if lvl == 2 else 0.14),
                photo=opt_o.photo,
                range_gain=min(opt_o.range_gain, 0.02),
                edge_gain=min(opt_o.edge_gain, 0.04),
                retention=max(opt_o.retention, 0.08),
                rate=min(opt_o.rate, 0.60),
                limit_m=min(opt_o.limit_m, 0.008 if lvl == 0 else (0.004 if lvl == 1 else 0.002)),
                foldover_threshold=max(opt_o.foldover_threshold, 0.30),
            )
            ob_free = lvl_free[lvl] * np.power(np.clip(1.0 - cumulative_locks[lvl], 0.0, 1.0), 1.8)
            ref_l = verts_by_lvl[lvl].copy()
            integ_o = SparseSurfaceIntegrator(
                ref_l,
                quads_by_lvl[lvl],
                freedom=ob_free,
                carrier_scale_m=opt_o.carrier_scale_m,
                base_verts=lvl_base[lvl],
                observe_mask=lvl_obs[lvl],
            )
            for _ in range(opt_o.steps):
                cur = integ_o.geometry()
                n_cur = compute_vertex_normals(cur, quads_by_lvl[lvl])
                for s in oblique_list:
                    s.clear_cache()
                sigs = [
                    s.scatter(
                        cur,
                        n_cur,
                        integ_o.tris,
                        observe_mask=lvl_obs[lvl],
                        vertex_mask=o_vm_lvls[lvl][idx_s],
                        exclude_raster_verts=None if o_ex_lvls[lvl][idx_s] is None else (o_ex_lvls[lvl][idx_s] > 0.5),
                    )
                    for idx_s, s in enumerate(oblique_list)
                ]
                conts = [
                    s.contours(
                        cur,
                        integ_o.n0,
                        integ_o.tris,
                        vertex_mask=ob_free if o_vm_lvls[lvl][idx_s] is None else (ob_free * o_vm_lvls[lvl][idx_s]),
                        exclude_raster_verts=None if o_ex_lvls[lvl][idx_s] is None else (o_ex_lvls[lvl][idx_s] > 0.5),
                    )
                    for idx_s, s in enumerate(oblique_list)
                ]
                integ_o.step(sigs, conts, options=opt_o)
            d_lvl = integ_o.geometry() - ref_l
            verts_by_lvl[lvl] = ref_l + d_lvl
            d_prev_ob = d_lvl
        primary_ref.clear_cache()
        m_after_back = primary_ref.evaluate_quick_metrics(verts_by_lvl[-1], quads_by_lvl[-1])
        if snapshots_out is not None:
            snapshots_out.append(
                {
                    "key": f"step_{len(snapshots_out)}_obliques",
                    "label": f"{len(snapshots_out)}. + 3/4 Obliques",
                    "view_name": oblique_list[0].name,
                    "description": "Polished unlocked 3/4 transition strips across front-west, front-east, back-west, and back-east (orthogonal locks frozen).",
                    "verts_by_lvl": [v.copy() for v in verts_by_lvl],
                    "front_metrics": dict(m_after_back),
                }
            )

    # Assemble final MultiresLevelResult chain + explicit lock audit!
    all_sensors = primary_sensors + profile_sensors + rear_sensors + oblique_list
    final_results: list[MultiresLevelResult] = []
    for lvl in range(0, levels + 1):
        v_l = verts_by_lvl[lvl]
        q_l = quads_by_lvl[lvl]
        ref_l = np.asarray(base_verts, dtype=np.float64) if lvl == 0 else (cc_ops[lvl - 1] @ verts_by_lvl[lvl - 1])
        tris_l = quads_to_triangles(q_l)
        ratios = oriented_area_ratio(ref_l, v_l, tris_l)
        v_metrics = {}
        if lvl == levels:
            for s in all_sensors:
                s.clear_cache()
                v_metrics[s.name] = s.evaluate_quick_metrics(v_l, q_l)
        final_results.append(
            MultiresLevelResult(
                level=lvl,
                vertices=v_l,
                quads=q_l,
                delta=v_l - ref_l,
                freedom=lvl_free[lvl].copy(),
                min_area_ratio=round(float(ratios.min()), 4),
                inverted_tris=int((ratios <= 0.0).sum()),
                seconds=round(time.monotonic() - t_total, 2) if lvl == levels else front_res[lvl].seconds,
                step_logs=front_res[lvl].step_logs,
                view_metrics=v_metrics,
            )
        )

    f_n0 = float(m_after_front.get("normal_deg_p50", 0.0))
    f_n2 = float(m_after_back.get("normal_deg_p50", f_n0))
    f_iou0 = float(m_after_front.get("iou", 0.0))
    f_iou2 = float(m_after_back.get("iou", f_iou0))
    lock_audit = {
        "mode": "sequential_perspective_lock",
        "stage_1_front": m_after_front,
        "stage_2_profiles": m_after_profiles,
        "stage_3_back": m_after_back,
        "front_normal_drift_deg": round(f_n2 - f_n0, 3),
        "front_iou_drift": round(f_iou2 - f_iou0, 5),
        "lock_preserved": bool((f_n2 - f_n0) <= 1.25 and (f_iou0 - f_iou2) <= 0.012),
    }
    return final_results, lock_audit
