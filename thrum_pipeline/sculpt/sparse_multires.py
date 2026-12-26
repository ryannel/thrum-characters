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
from scipy.sparse.linalg import cg, spsolve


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
) -> np.ndarray:
    """Compute smooth carrier normals so scalar offsets glide cleanly across tight creases."""
    original = compute_vertex_normals(ref_verts, faces)
    if not scale_m or scale_m <= 0.0:
        return original
    mass = area / (float(scale_m) ** 2)
    filtered = unit_vectors(solve_spd_linear(sparse.diags(mass) + D.T @ D, mass[:, None] * original))
    return unit_vectors(0.05 * original + 0.95 * filtered)


def damp_foldovers(
    ref_verts: np.ndarray,
    proposal_verts: np.ndarray,
    tris: np.ndarray,
    D: sparse.csr_matrix,
    *,
    threshold: float = 0.28,
    max_edge_stretch: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Locally backtrack neighbourhoods where oriented area drops or edges over-stretch."""
    diff = proposal_verts - ref_verts
    A = abs(D).T @ abs(D)
    mass = np.asarray(A.sum(axis=1)).reshape(-1)
    w = np.ones(len(ref_verts), dtype=np.float64)
    ref_el = None
    if max_edge_stretch is not None and max_edge_stretch > 1.0:
        ref_el = np.maximum(1e-7, np.linalg.norm(D @ ref_verts, axis=1))
        edges_coo = D.tocoo()
        # Extract (a, b) edge endpoints directly from D rows
        e_a = edges_coo.col[edges_coo.data < 0]
        e_b = edges_coo.col[edges_coo.data > 0]
    for _ in range(28):
        v = ref_verts + w[:, None] * diff
        r = oriented_area_ratio(ref_verts, v, tris)
        bad_tri = r < threshold
        bad_pins_list = [np.unique(tris[bad_tri])] if np.any(bad_tri) else []
        if ref_el is not None:
            cur_el = np.linalg.norm(D @ v, axis=1)
            el_ratio = cur_el / ref_el
            bad_edge = (el_ratio > max_edge_stretch) | (el_ratio < (1.0 / max_edge_stretch))
            if np.any(bad_edge):
                bad_pins_list.append(np.unique(np.concatenate([e_a[bad_edge], e_b[bad_edge]])))
        if not bad_pins_list:
            return v, w
        pins = np.unique(np.concatenate(bad_pins_list))
        accept = np.ones(len(w), dtype=np.float64)
        accept[pins] = 0.56
        for _ in range(3):
            accept = np.minimum(accept, (A @ accept) / np.maximum(mass, 1.0))
        w *= accept
    # Final safety fallback: zero out any still-bad triangles
    v = ref_verts + w[:, None] * diff
    r = oriented_area_ratio(ref_verts, v, tris)
    bad = r < threshold
    if np.any(bad):
        w[np.unique(tris[bad])] = 0.0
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
        vis_w = (
            inside.astype(np.float64)
            * smooth_ramp(self.z_tol_m, self.z_tol_m * 0.16, dz_vis)
            * smooth_ramp(0.18, 0.67, facing)
            * _bilinear_sample(self.valid, uv)
            * (1.0 - 0.55 * _bilinear_sample(self.exclude, uv))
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
            n_w = vis_w * self.normal_weight * smooth_ramp(0.25, 0.78, cos_sim)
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
            * (1.0 - 0.55 * self.exclude[ys[valid_c], xs[valid_c]])
        )
        rows = np.arange(len(tri_v), dtype=np.int32).repeat(3)
        cols = tri_v.ravel()
        B = sparse.csr_matrix((sens.ravel(), (rows, cols)), shape=(len(tri_v), num_v))
        return B, -d_m, w_c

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
    ) -> None:
        self.ref = np.asarray(ref_verts, dtype=np.float64).copy()
        self.faces = np.asarray(faces, dtype=np.int32)
        self.tris = quads_to_triangles(self.faces)
        self.a, self.b, self.D = edge_incidence(self.faces, len(self.ref))
        self.area = _surface_spacing(self.D, self.ref)
        self.h = np.sqrt(self.area)
        self.n0 = smooth_carrier_normals(self.ref, self.faces, self.area, self.D, carrier_scale_m)
        self.free = (
            np.ones(len(self.ref), dtype=np.float64)
            if freedom is None
            else np.clip(np.asarray(freedom, dtype=np.float64), 0.0, 1.0)
        )
        self.current = np.zeros(len(self.ref), dtype=np.float64)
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

    def geometry(self) -> np.ndarray:
        return self.ref + self.n0 * self.current[:, None]

    def step(
        self,
        signals: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]],
        contours: list[tuple[sparse.csr_matrix, np.ndarray, np.ndarray]],
        *,
        options: LevelOptions | None = None,
        extra_linear_terms: list[tuple[sparse.csr_matrix, np.ndarray, np.ndarray]] | None = None,
        prior: tuple[np.ndarray, np.ndarray] | None = None,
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
        confidence = np.sqrt(trust[a] * trust[b]) * smooth_ramp(0.22, 0.91, edge_cos)
        edge_w = opt.photo * confidence * self.metric
        keep_w = (opt.retention + 0.18 * (1.0 - np.minimum(confidence, 1.0))) * self.metric

        pin = self.area / (opt.radius**2) + 25.0 * (1.0 - self.free) ** 2
        w_depth = dtrust * opt.range_gain * self.area / (0.029**2)
        goal = h_gap + self.current

        bvec = D.T @ (edge_w * (slope + D @ self.current)) + w_depth * goal
        if prior is not None:
            hint, weight = prior
            pin = pin + weight
            bvec = bvec + weight * hint

        # Scale-normalized biharmonic stiffness + fold-adaptive crease stabilizer:
        # Keeps coarse body quads (knees/bust/clavicles) unlocked while preventing fine-quad noise
        # on the face and diagonal quad sawtooth inside steep >35-deg folds (inframammary crease, axilla).
        v_fold = np.zeros(len(self.ref), dtype=np.float64)
        e_steep = smooth_ramp(0.86, 0.45, edge_cos)
        np.maximum.at(v_fold, a, e_steep)
        np.maximum.at(v_fold, b, e_steep)
        reg = opt.stiff * np.clip(0.003 / self.h, 0.55, 3.2) * (1.0 + 3.0 * v_fold)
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
        _, alpha = damp_foldovers(
            self.ref,
            self.ref + self.n0 * trial[:, None],
            self.tris,
            self.D,
            threshold=opt.foldover_threshold,
            max_edge_stretch=opt.max_edge_stretch,
        )
        self.current = trial * alpha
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


def run_progressive_multires_sculpt(
    base_verts: np.ndarray,
    base_quads: np.ndarray,
    sensors: list[ViewSensor],
    *,
    freedom: np.ndarray | None = None,
    observe_mask: np.ndarray | None = None,
    levels: int = 1,
    level_options: dict[int, LevelOptions] | None = None,
    extra_constraints_fn: Any = None,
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
            free = op @ free
            if obs_m is not None:
                obs_m = op @ obs_m
            for idx_s in range(len(sensors)):
                if sensor_vmasks[idx_s] is not None:
                    sensor_vmasks[idx_s] = np.clip(op @ sensor_vmasks[idx_s], 0.0, 1.0)
                if sensor_exraster[idx_s] is not None:
                    sensor_exraster[idx_s] = op @ sensor_exraster[idx_s]
        ref = v.copy()
        opt = default_opts.get(lvl, default_opts[min(lvl, max(default_opts))])
        integrator = SparseSurfaceIntegrator(ref, q, freedom=free, carrier_scale_m=opt.carrier_scale_m)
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
                )
                for idx_s, s in enumerate(sensors)
            ]
            conts = [
                s.contours(
                    cur,
                    integrator.n0,
                    integrator.tris,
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
            log = integrator.step(sigs, conts, options=opt, extra_linear_terms=extras)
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
