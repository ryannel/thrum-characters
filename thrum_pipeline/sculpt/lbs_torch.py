"""Differentiable PyTorch GNM Body v4 kinematics, LBS, pinhole projection, and mesh priors.

Matches GNM Body v4 (`gnm_body_v4.npz`) and Blender's HORIZONTAL pinhole camera model
exactly (GNM Y-up <-> Blender Z-up conversion handled explicitly) with sparse Laplacian
smoothness, local detail preservation (for ears, hands, and feet), and rigid coupling for
eyeballs and dental arches.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, GNMBodyAdapter


def rodrigues_batch(rotvec: torch.Tensor) -> torch.Tensor:
    """Convert `(..., 3)` axis-angle vectors to `(..., 3, 3)` rotation matrices smoothly at 0."""
    orig_shape = rotvec.shape[:-1]
    rv = rotvec.reshape(-1, 3)
    theta2 = (rv * rv).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-6
    # Safe Taylor expansion near 0 so autograd never sees 0/0.
    c1 = torch.where(small, 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0, torch.sin(theta) / theta)
    c2 = torch.where(small, 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))

    zero = torch.zeros_like(rv[:, 0])
    kx, ky, kz = rv[:, 0], rv[:, 1], rv[:, 2]
    K = torch.stack(
        [
            torch.stack([zero, -kz, ky], dim=-1),
            torch.stack([kz, zero, -kx], dim=-1),
            torch.stack([-ky, kx, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=rv.dtype, device=rv.device).unsqueeze(0).expand(rv.shape[0], 3, 3)
    R = eye + c1.unsqueeze(-1) * K + c2.unsqueeze(-1) * (K @ K)
    return R.reshape(*orig_shape, 3, 3)


def gnm_yup_to_blender_zup_torch(verts_yup: torch.Tensor) -> torch.Tensor:
    """Convert GNM/glTF Y-up `(X, Y, Z)` (facing `+Z`) to Blender Z-up `(X, -Z, Y)` (facing `-Y`)."""
    return torch.stack([verts_yup[..., 0], -verts_yup[..., 2], verts_yup[..., 1]], dim=-1)


def project_blender_pinhole_torch(
    verts_bl: torch.Tensor,
    *,
    cam_pos: torch.Tensor,
    right: torch.Tensor,
    up: torch.Tensor,
    fwd: torch.Tensor,
    fx: float,
    cx: float,
    cy: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project Blender Z-up `(N, 3)` vertices to `(N, 2)` pixel `(u, v)` and `(N,)` depth `zc`."""
    rel = verts_bl - cam_pos.unsqueeze(0)
    xc = rel @ right
    yc = rel @ up
    zc = rel @ fwd
    inv_z = 1.0 / torch.clamp(zc, min=1e-4)
    u = fx * (xc * inv_z) + cx
    v = -fx * (yc * inv_z) + cy
    return torch.stack([u, v], dim=-1), zc


def orbit_camera_basis_torch(
    target_bl: torch.Tensor,
    azimuth_rad: torch.Tensor,
    elevation_rad: torch.Tensor,
    distance_m: torch.Tensor,
    focal_mm: float,
    width: int,
    height: int,
    sensor_width_mm: float = 36.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float, float]:
    """Differentiable Blender HORIZONTAL pinhole orbit camera basis for Stage A bundle adjustment."""
    ca = torch.cos(azimuth_rad)
    sa = torch.sin(azimuth_rad)
    ce = torch.cos(elevation_rad)
    se = torch.sin(elevation_rad)
    dir_vec = torch.stack([sa * ce, -ca * ce, se])
    cam_pos = target_bl + dir_vec * distance_m
    fwd = target_bl - cam_pos
    fwd = fwd / torch.clamp(torch.linalg.norm(fwd), min=1e-8)
    z_axis = torch.tensor([0.0, 0.0, 1.0], dtype=target_bl.dtype, device=target_bl.device)
    right = torch.cross(fwd, z_axis, dim=-1)
    right = right / torch.clamp(torch.linalg.norm(right), min=1e-8)
    up = torch.cross(right, fwd, dim=-1)
    up = up / torch.clamp(torch.linalg.norm(up), min=1e-8)
    fx = (float(focal_mm) / float(sensor_width_mm)) * float(width)
    return cam_pos, right, up, fwd, fx, float(width) * 0.5, float(height) * 0.5


def orbit_camera_basis(
    target_bl: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float,
    distance_m: float,
    focal_mm: float,
    width: int,
    height: int,
    sensor_width_mm: float = 36.0,
) -> dict[str, Any]:
    """Compute exact Blender HORIZONTAL pinhole camera basis matching `known_geometry.py`."""
    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    dir_vec = np.array(
        [math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)],
        dtype=np.float64,
    )
    tgt = np.asarray(target_bl, dtype=np.float64)
    cam_pos = tgt + dir_vec * float(distance_m)
    fwd = tgt - cam_pos
    fwd /= max(1e-12, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    rlen = float(np.linalg.norm(right))
    right = np.array([1.0, 0.0, 0.0]) if rlen < 1e-8 else right / rlen
    up = np.cross(right, fwd)
    up /= max(1e-12, float(np.linalg.norm(up)))
    fx = (float(focal_mm) / float(sensor_width_mm)) * float(width)
    return {
        "cam_pos": cam_pos,
        "right": right,
        "up": up,
        "fwd": fwd,
        "fx": fx,
        "cx": float(width) * 0.5,
        "cy": float(height) * 0.5,
        "width": int(width),
        "height": int(height),
    }


def build_uniform_laplacian_and_edges(
    num_verts: int,
    triangles: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Build sparse Laplacian `(I - D^-1 A)`, averaging operator `(D^-1 A)`, and undirected edges `(E, 2)`."""
    t = np.asarray(triangles, dtype=np.int64)
    e01 = np.sort(t[:, [0, 1]], axis=1)
    e12 = np.sort(t[:, [1, 2]], axis=1)
    e20 = np.sort(t[:, [2, 0]], axis=1)
    edges = np.unique(np.vstack([e01, e12, e20]), axis=0)

    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    deg = np.bincount(src, minlength=num_verts).astype(np.float32)
    inv_deg = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)

    # L = I - D^{-1} A -> (L @ V)_i = V_i - mean_{j in N(i)} V_j
    diag_idx = np.arange(num_verts, dtype=np.int64)
    rows = np.concatenate([diag_idx, src])
    cols = np.concatenate([diag_idx, dst])
    vals = np.concatenate([np.ones(num_verts, dtype=np.float32), -inv_deg[src]])
    lap = torch.sparse_coo_tensor(
        torch.from_numpy(np.vstack([rows, cols])),
        torch.from_numpy(vals),
        size=(num_verts, num_verts),
    ).coalesce()

    # Smooth diffusion operator S = 0.5 * I + 0.5 * D^{-1} A (self-loop for isolated non-skin verts)
    iso = np.flatnonzero(deg == 0)
    s_rows = np.concatenate([diag_idx, src])
    s_cols = np.concatenate([diag_idx, dst])
    s_diag = np.full(num_verts, 0.5, dtype=np.float32)
    s_diag[iso] = 1.0
    s_vals = np.concatenate([s_diag, 0.5 * inv_deg[src]])
    smooth_op = torch.sparse_coo_tensor(
        torch.from_numpy(np.vstack([s_rows, s_cols])),
        torch.from_numpy(s_vals),
        size=(num_verts, num_verts),
    ).coalesce()
    return lap, smooth_op, edges


def build_edge_face_adjacency(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return interior mesh edges `(E_int, 2)` and their two incident face indices `(E_int, 2)`."""
    t = np.asarray(triangles, dtype=np.int32)
    edge_map: dict[tuple[int, int], list[int]] = {}
    for fi in range(len(t)):
        a, b, c = int(t[fi, 0]), int(t[fi, 1]), int(t[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            if key in edge_map:
                edge_map[key].append(fi)
            else:
                edge_map[key] = [fi]
    int_edges = []
    adj_faces = []
    for (u, v), flist in edge_map.items():
        if len(flist) == 2:
            int_edges.append((u, v))
            adj_faces.append((flist[0], flist[1]))
    return np.asarray(int_edges, dtype=np.int32), np.asarray(adj_faces, dtype=np.int32)


class DifferentiableGNMBody:
    """Fast PyTorch wrapper around `GNM Body v4` for multi-view parametric + freeform sculpting."""

    def __init__(self, adapter: GNMBodyAdapter | None = None, device: str = "cpu") -> None:
        self.adapter = adapter if adapter is not None else GNMBodyAdapter(DEFAULT_GNM_BODY_NPZ)
        self.device = torch.device(device)
        raw = np.load(self.adapter.npz_path, allow_pickle=True)

        self.triangles_np = np.asarray(raw["triangles"], dtype=np.int32)
        self.num_verts = self.adapter.num_vertices
        self.num_joints = len(self.adapter.control_joint_names)
        self.parents = self.adapter.control_parents.tolist()

        self.v_tmpl = torch.tensor(self.adapter.template_vertices, dtype=torch.float32, device=self.device)
        self.j_tmpl = torch.tensor(self.adapter.template_joints, dtype=torch.float32, device=self.device)
        self.v_basis = torch.tensor(self.adapter.identity_basis, dtype=torch.float32, device=self.device)  # (352, N, 3)
        self.j_basis = torch.tensor(self.adapter.joint_identity_basis, dtype=torch.float32, device=self.device)  # (352, 64, 3)

        # Control skinning weights stored as (64, N) -> transpose to (N, 64)
        w64 = np.asarray(raw["skinning_weights"], dtype=np.float32).T
        w64 = w64 / np.maximum(w64.sum(axis=1, keepdims=True), 1e-8)
        self.weights_64 = torch.tensor(w64, dtype=torch.float32, device=self.device)

        # Skin-only triangles & adjacency for silhouette detection (excludes interior eyeballs/teeth/tongue).
        skin_mask = self.adapter.vertex_groups["skin"] > 0.5
        self.skin_mask_np = skin_mask
        self.skin_mask = torch.tensor(skin_mask, dtype=torch.bool, device=self.device)
        skin_tri_mask = np.all(skin_mask[self.triangles_np], axis=1)
        self.skin_triangles_np = self.triangles_np[skin_tri_mask]
        self.skin_int_edges, self.skin_adj_faces = build_edge_face_adjacency(self.skin_triangles_np)

        # Sparse Laplacian, smoothing diffusion operator, & edges on the skin surface.
        self.laplacian, self.smooth_op, self.skin_edges_np = build_uniform_laplacian_and_edges(
            self.num_verts, self.skin_triangles_np
        )
        self.laplacian = self.laplacian.to(self.device)
        self.smooth_op = self.smooth_op.to(self.device)
        self.skin_edges = torch.tensor(self.skin_edges_np, dtype=torch.long, device=self.device)

        # Identity dimension groups
        self.dim_groups: dict[str, list[int]] = {}
        for i, name in enumerate(self.adapter.identity_names):
            pref = name.split("_")[0]
            self.dim_groups.setdefault(pref, []).append(i)

        # Region masks for local detail preservation (ears, hands, feet, eyes, mouth).
        vg = self.adapter.vertex_groups
        y = self.adapter.template_vertices[:, 1]
        ymin = float(y[skin_mask].min())
        self.ears_mask = torch.tensor(vg["ears"] > 0.5, dtype=torch.bool, device=self.device)
        self.hands_mask = torch.tensor((vg["left_hand"] > 0.5) | (vg["right_hand"] > 0.5), dtype=torch.bool, device=self.device)
        self.feet_mask = torch.tensor(skin_mask & (y < ymin + 0.095), dtype=torch.bool, device=self.device)
        self.head_mask = torch.tensor(vg["head"] > 0.5, dtype=torch.bool, device=self.device)

        # Precompute topological order for FK (parents always < children in GNM, verified defensively).
        order: list[int] = []
        visited = set()
        while len(order) < self.num_joints:
            for j in range(self.num_joints):
                p = self.parents[j]
                if j not in visited and (p < 0 or p in visited):
                    order.append(j)
                    visited.add(j)
        self.fk_order = order

        # Build sparse top-4 skinning lookup for ultra-fast LBS (avoids dense (N, 64) matmul!).
        top_idx = np.argsort(-w64, axis=1)[:, :4]
        top_w = np.take_along_axis(w64, top_idx, axis=1)
        top_w = top_w / np.maximum(top_w.sum(axis=1, keepdims=True), 1e-8)
        self.lbs_idx = torch.tensor(top_idx, dtype=torch.long, device=self.device)  # (N, 4)
        self.lbs_w = torch.tensor(top_w, dtype=torch.float32, device=self.device)  # (N, 4)

    def diffuse(self, field: torch.Tensor, steps: int = 8) -> torch.Tensor:
        """Apply differentiable graph-Laplacian brush diffusion (`steps` passes) for silky-smooth sculpting."""
        x = field
        for _ in range(int(steps)):
            x = torch.sparse.mm(self.smooth_op, x)
        return x

    def evaluate_neutral(
        self,
        beta: torch.Tensor,
        delta_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(verts_yup (N, 3), joints_yup (64, 3))`."""
        verts = self.v_tmpl + torch.tensordot(beta, self.v_basis, dims=([0], [0]))
        joints = self.j_tmpl + torch.tensordot(beta, self.j_basis, dims=([0], [0]))
        if delta_v is not None:
            verts = verts + delta_v
        return verts, joints

    def pose_lbs(
        self,
        verts_rest: torch.Tensor,
        joints_rest: torch.Tensor,
        joint_rotvecs: torch.Tensor,
        root_translation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply differentiable 64-joint forward kinematics + LBS in Y-up coordinates."""
        R_local = rodrigues_batch(joint_rotvecs)  # (64, 3, 3)
        world_R: list[torch.Tensor | None] = [None] * self.num_joints
        world_t: list[torch.Tensor | None] = [None] * self.num_joints

        for j in self.fk_order:
            p = self.parents[j]
            if p < 0:
                Rj = R_local[j]
                tj = joints_rest[j] if root_translation is None else (joints_rest[j] + root_translation)
            else:
                Rp = world_R[p]
                tp = world_t[p]
                assert Rp is not None and tp is not None
                offset = joints_rest[j] - joints_rest[p]
                Rj = Rp @ R_local[j]
                tj = tp + Rp @ offset
            world_R[j] = Rj
            world_t[j] = tj

        W_R = torch.stack([r for r in world_R if r is not None], dim=0)  # (64, 3, 3)
        W_t = torch.stack([t for t in world_t if t is not None], dim=0)  # (64, 3)

        # Skinning transform per joint: v' = W_R[j] @ (v - joints_rest[j]) + W_t[j]
        # Equivalently: M_R = W_R, M_t = W_t - W_R @ joints_rest
        M_t = W_t - torch.einsum("jkl,jl->jk", W_R, joints_rest)  # (64, 3)

        # Fast top-4 sparse LBS blend
        R_v = W_R[self.lbs_idx]  # (N, 4, 3, 3)
        t_v = M_t[self.lbs_idx]  # (N, 4, 3)
        # Apply each of the 4 joint transforms to verts_rest
        posed_k = torch.einsum("nkij,nj->nki", R_v, verts_rest) + t_v  # (N, 4, 3)
        return (posed_k * self.lbs_w.unsqueeze(-1)).sum(dim=1)

    def couple_rigid_internal_parts(
        self,
        verts_neutral_np: np.ndarray,
        verts_sculpted_np: np.ndarray,
    ) -> np.ndarray:
        """Keep eyeballs, corneas, teeth, and tongue rigidly attached to sculpted sockets/jaw.

        Prevents non-rigid squashing or eye-lid penetration after freeform skin sculpting.
        """
        out = verts_sculpted_np.copy()
        vg = self.adapter.vertex_groups

        def _shift_part(part_mask: np.ndarray, anchor_mask: np.ndarray) -> None:
            if not np.any(part_mask) or not np.any(anchor_mask):
                return
            shift = (verts_sculpted_np[anchor_mask] - verts_neutral_np[anchor_mask]).mean(axis=0)
            out[part_mask] = verts_neutral_np[part_mask] + shift

        # Left & right eyes follow their sculpted orbital rings rigidly
        _shift_part(vg["left_eye"] > 0.5, vg["left_orbital_region"] > 0.5)
        _shift_part(vg["right_eye"] > 0.5, vg["right_orbital_region"] > 0.5)
        # Upper teeth follow upper lip/nose base; lower teeth & tongue follow chin/lower lip
        _shift_part(vg["upper_teeth_and_gums"] > 0.5, vg["upper_lip_region"] > 0.5)
        _shift_part(vg["lower_teeth_and_gums"] > 0.5, vg["chin_region"] > 0.5)
        _shift_part(vg["tongue"] > 0.5, vg["chin_region"] > 0.5)
        return out
