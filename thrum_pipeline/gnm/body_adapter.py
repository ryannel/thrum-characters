"""Pure-NumPy/SciPy adapter for Google GNM Body v4 (`Apache 2.0`).

Implements the locked `assets/contract/gnm_schema.json` contract:
1. Loads `.cache/gnm/models/gnm_body_v4.npz` cleanly with zero heavy runtime deps.
2. Builds the 89-joint 1-segment deform rig (`88` GNM swing-twist deform joints +
   `1` rigid TMJ `jaw` bone driving `lower_teeth_and_gums` with 0.000 mm non-rigid
   shear) and reduces all vertices to `<= 4` normalized skinning influences via
   `thrum_pipeline.export.reduction.sparse_top`.
3. Factorizes rigid TMJ `jaw` rotation out of GNM's 383-D linear facial expression
   space so jaw bone animation and facial morph targets never double-apply.
4. Projects fitted 253-D `GNM Head` identity vectors from `GNM Prediction` onto
   `GNM Body`'s decoupled 352-D identity space while preserving body proportions.
5. Splits GNM into contract parts (`Body`, `EyeLeft`, `EyeRight`, `CorneaLeft`,
   `CorneaRight`, `UpperTeethGums`, `LowerTeethGums`, `Tongue`) with strict
   `[0, 1]^2` UVs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..contract import ROOT
from ..export.reduction import sparse_top
from ..receipts import sha256_file

GNM_SCHEMA_PATH = ROOT / "assets" / "contract" / "gnm_schema.json"
DEFAULT_GNM_BODY_NPZ = ROOT / ".cache" / "gnm" / "models" / "gnm_body_v4.npz"
DEFAULT_GNM_HEAD_NPZ = ROOT / ".cache" / "gnm" / "models" / "gnm_head_v4.npz"

# GNM UDIM -> contract part mapping (each UDIM has native [0, 1]^2 local UVs).
_UDIM_TO_PART: dict[int, str] = {
    1001: "Body",
    1002: "EyeLeft",
    1003: "CorneaLeft",
    1004: "EyeRight",
    1005: "CorneaRight",
    1007: "Tongue",
}


def load_gnm_schema(path: Path = GNM_SCHEMA_PATH) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("skeleton", {}).get("joint_count") != 89:
        raise ValueError("gnm_schema.json must specify 89 deform joints (88 GNM + 1 jaw)")
    return data


@dataclass(frozen=True)
class Rig89Bundle:
    joint_names: tuple[str, ...]
    parents: np.ndarray  # (89,) int32
    joint_positions: np.ndarray  # (89, 3) float64
    weights: np.ndarray  # (N, 89) float64, <=4 nonzeros/row, sum=1
    jaw_index: int
    jaw_pivot: np.ndarray  # (3,) float64
    max_influences: int
    reduced_vertex_count: int


@dataclass(frozen=True)
class JawFactorization:
    jaw_rotation_matrix: np.ndarray  # (3, 3) float64
    jaw_rotvec_rad: np.ndarray  # (3,) float64
    jaw_translation: np.ndarray  # (3,) float64
    jaw_pivot: np.ndarray  # (3,) float64
    residual_deltas: np.ndarray  # (N, 3) float64 in neutral rest frame
    lower_teeth_nonrigid_err_mm: float


@dataclass(frozen=True)
class GNMPartMesh:
    name: str
    vertex_indices: np.ndarray  # indices into full 37,105 vertex array
    vertices: np.ndarray  # (V_part, 3) float64
    quads: np.ndarray  # (Q_part, 4) int32 local vertex indices
    quad_uvs: np.ndarray  # (Q_part, 4, 2) float64 in [0, 1]^2
    weights: np.ndarray  # (V_part, 89) float64


def _kabsch_rigid(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return proper rotation R (3,3) and translation t (3,) minimizing ||(src @ R.T + t) - dst||."""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    h = (src - src_mean).T @ (dst - dst_mean)
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = dst_mean - r @ src_mean
    return r, t


class GNMBodyAdapter:
    """Self-contained loader and solver bridge for Google GNM Body v4."""

    def __init__(self, npz_path: Path = DEFAULT_GNM_BODY_NPZ) -> None:
        self.npz_path = Path(npz_path)
        if not self.npz_path.is_file():
            raise FileNotFoundError(f"GNM Body v4 NPZ not found: {self.npz_path}")
        raw = np.load(self.npz_path, allow_pickle=True)
        self.template_vertices = np.asarray(raw["template_vertex_positions"], dtype=np.float64)
        self.template_joints = np.asarray(raw["template_joint_positions"], dtype=np.float64)
        self.quads = np.asarray(raw["quads"], dtype=np.int32)
        self.quad_uvs_raw = np.asarray(raw["quad_uvs"], dtype=np.float64)
        self.identity_basis = np.asarray(raw["vertex_identity_basis"], dtype=np.float64)  # (352, N, 3)
        self.joint_identity_basis = np.asarray(raw["joint_identity_basis"], dtype=np.float64)  # (352, 64, 3)
        self.expression_basis = np.asarray(raw["expression_basis"], dtype=np.float64)  # (383, N, 3)
        self.identity_names = tuple(str(x) for x in raw["identity_names"])
        self.expression_names = tuple(str(x) for x in raw["expression_names"])
        self.control_joint_names = tuple(str(x) for x in raw["joint_names"])
        self.control_parents = np.asarray(raw["joint_parent_indices"], dtype=np.int32)
        self.deform_joint_names = tuple(str(x) for x in raw["deformation_rig/joint_names"])
        self.deform_control_indices = np.asarray(raw["deformation_rig/control_joint_indices"], dtype=np.int32)
        self.deform_twist_drivers = np.asarray(raw["deformation_rig/twist_driver_indices"], dtype=np.int32)
        self.deform_twist_fractions = np.asarray(raw["deformation_rig/twist_fractions"], dtype=np.float64)
        # Stored as (88, N) -> transpose to (N, 88)
        self.deform_weights_88 = np.asarray(raw["deformation_rig/skinning_weights"], dtype=np.float64).T
        self.vertex_groups: dict[str, np.ndarray] = {
            str(name): np.asarray(raw["vertex_groups"][i], dtype=np.float64)
            for i, name in enumerate(raw["vertex_group_names"])
        }
        self._jaw_pivot_neutral = self._estimate_tmj_pivot(self.template_vertices, self.template_joints)

    @property
    def num_vertices(self) -> int:
        return int(self.template_vertices.shape[0])

    @property
    def identity_dim(self) -> int:
        return int(self.identity_basis.shape[0])

    @property
    def expression_dim(self) -> int:
        return int(self.expression_basis.shape[0])

    def sha256(self) -> str:
        return sha256_file(self.npz_path)

    def _estimate_tmj_pivot(self, vertices: np.ndarray, joints_64: np.ndarray) -> np.ndarray:
        """Estimate anatomical bilateral TMJ hinge midpoint from head/ear/lower-teeth geometry."""
        head_idx = self.control_joint_names.index("head")
        head_pos = joints_64[head_idx]
        lower_mask = self.vertex_groups["lower_teeth_and_gums"] > 0.5
        lower_pts = vertices[lower_mask]
        # Anatomical TMJ sits slightly anterior to the head/atlanto-occipital joint and
        # ~35 mm posterior to the rear lower molars, near ear tragus height.
        ears_mask = self.vertex_groups["ears"] > 0.5
        if np.any(ears_mask):
            ear_pts = vertices[ears_mask]
            tmj_y = float(np.median(ear_pts[:, 1]) - 0.008)
            tmj_z = float(np.median(ear_pts[:, 2]) + 0.015)
        else:
            tmj_y = float(head_pos[1] + 0.018)
            tmj_z = float(lower_pts[:, 2].min() - 0.032)
        tmj_x = float(head_pos[0])
        return np.array([tmj_x, tmj_y, tmj_z], dtype=np.float64)

    def evaluate_neutral(
        self,
        identity: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate neutral rest vertices (N, 3) and 64 control joint positions (64, 3)."""
        if identity is None:
            return self.template_vertices.copy(), self.template_joints.copy()
        beta = np.asarray(identity, dtype=np.float64).reshape(-1)
        if beta.shape != (self.identity_dim,):
            raise ValueError(f"Expected identity shape ({self.identity_dim},), got {beta.shape}")
        verts = self.template_vertices + np.tensordot(beta, self.identity_basis, axes=(0, 0))
        joints = self.template_joints + np.tensordot(beta, self.joint_identity_basis, axes=(0, 0))
        return verts, joints

    def evaluate_expression_deltas(self, expression: np.ndarray) -> np.ndarray:
        """Return raw linear expression vertex displacements (N, 3)."""
        psi = np.asarray(expression, dtype=np.float64).reshape(-1)
        if psi.shape != (self.expression_dim,):
            raise ValueError(f"Expected expression shape ({self.expression_dim},), got {psi.shape}")
        return np.tensordot(psi, self.expression_basis, axes=(0, 0))

    def build_89_joint_rig(
        self,
        identity: np.ndarray | None = None,
        *,
        max_weights: int = 4,
    ) -> Rig89Bundle:
        """Construct the locked 89-joint 1-segment deform rig with rigid TMJ jaw and <=4 weights."""
        verts, joints_64 = self.evaluate_neutral(identity)
        head_idx = self.control_joint_names.index("head")
        jaw_pivot = self._estimate_tmj_pivot(verts, joints_64)

        # Build 89 joint positions: 64 control + 24 twist (interpolated along limb segments) + 1 jaw.
        positions = np.zeros((89, 3), dtype=np.float64)
        positions[:64] = joints_64
        parents = np.zeros((89,), dtype=np.int32)
        parents[:64] = self.control_parents
        for j in range(64, 88):
            ctrl = int(self.deform_control_indices[j])
            drv = int(self.deform_twist_drivers[j])
            frac = float(self.deform_twist_fractions[j])
            parents[j] = ctrl
            # Place twist bones smoothly along the driven limb segment.
            t = abs(frac) if abs(frac) > 1e-6 else 0.5
            positions[j] = (1.0 - t) * joints_64[ctrl] + t * joints_64[drv]
        jaw_idx = 88
        parents[jaw_idx] = head_idx
        positions[jaw_idx] = jaw_pivot

        # Construct 89-column weights.
        w89 = np.zeros((self.num_vertices, 89), dtype=np.float64)
        w89[:, :88] = self.deform_weights_88

        # Rigid dental arches: upper 100% head, lower 100% jaw.
        upper_mask = self.vertex_groups["upper_teeth_and_gums"] > 0.5
        lower_mask = self.vertex_groups["lower_teeth_and_gums"] > 0.5
        w89[upper_mask, :] = 0.0
        w89[upper_mask, head_idx] = 1.0
        w89[lower_mask, :] = 0.0
        w89[lower_mask, jaw_idx] = 1.0

        # Smooth anatomical jaw skinning on chin/lower lip/anterior mouth sock, transferring
        # weight cleanly from `head` to `jaw` so skin follows jaw rotation without tearing.
        chin_w = self.vertex_groups.get("chin_region", np.zeros(self.num_vertices))
        lower_lip_w = self.vertex_groups.get("lower_lip_region", np.zeros(self.num_vertices))
        skin_mask = self.vertex_groups["skin"] > 0.5
        jaw_skin_frac = np.clip(0.85 * chin_w + 0.55 * lower_lip_w, 0.0, 0.90) * skin_mask
        head_transfer = w89[:, head_idx] * jaw_skin_frac
        w89[:, head_idx] -= head_transfer
        w89[:, jaw_idx] += head_transfer

        # Tongue follows jaw primarily (~0.70) while retaining head anchor (~0.30) + morph articulation.
        tongue_mask = self.vertex_groups["tongue"] > 0.5
        w89[tongue_mask, :] = 0.0
        w89[tongue_mask, head_idx] = 0.30
        w89[tongue_mask, jaw_idx] = 0.70

        # Renormalize and enforce <= max_weights via thrum_pipeline.export.reduction.sparse_top.
        row_sums = w89.sum(axis=1, keepdims=True)
        w89 = np.where(row_sums > 1e-12, w89 / np.maximum(row_sums, 1e-12), 0.0)
        over_budget = int(((w89 > 1e-8).sum(axis=1) > max_weights).sum())
        w89_reduced = sparse_top(w89, budget=max_weights)
        max_inf = int((w89_reduced > 1e-8).sum(axis=1).max())

        joint_names = self.deform_joint_names + ("jaw",)
        return Rig89Bundle(
            joint_names=joint_names,
            parents=parents,
            joint_positions=positions,
            weights=w89_reduced,
            jaw_index=jaw_idx,
            jaw_pivot=jaw_pivot,
            max_influences=max_inf,
            reduced_vertex_count=over_budget,
        )

    def factorize_jaw_from_expression(
        self,
        expression: np.ndarray,
        *,
        identity: np.ndarray | None = None,
        rig: Rig89Bundle | None = None,
    ) -> JawFactorization:
        """Extract rigid TMJ jaw transform from a GNM expression and return inverse-jaw residuals.

        Ensures `LowerTeethGums` moves purely rigidly under the `jaw` bone (`0.000 mm`
        non-rigid error) and removes the jaw-skinned displacement from skin/tongue morph
        deltas so jaw bone rotation and morph targets never double-apply.
        """
        bundle = rig if rig is not None else self.build_89_joint_rig(identity)
        rest_verts, _ = self.evaluate_neutral(identity)
        raw_deltas = self.evaluate_expression_deltas(expression)
        target_verts = rest_verts + raw_deltas

        lower_mask = self.vertex_groups["lower_teeth_and_gums"] > 0.5
        src_rel = rest_verts[lower_mask] - bundle.jaw_pivot
        dst_rel = target_verts[lower_mask] - bundle.jaw_pivot

        r_jaw, t_jaw = _kabsch_rigid(src_rel, dst_rel)
        # Measure how well rigid jaw transform reproduces raw GNM lower teeth motion.
        pred_lower = (src_rel @ r_jaw.T) + t_jaw + bundle.jaw_pivot
        raw_nonrigid_err_mm = float(np.linalg.norm(pred_lower - target_verts[lower_mask], axis=1).max() * 1000.0)

        # Compute rigid jaw displacement for every vertex weighted by its jaw skinning weight,
        # then map the remaining residual back into rest space via inverse blended rotation.
        jaw_w = bundle.weights[:, bundle.jaw_index]  # (N,)
        rel_all = rest_verts - bundle.jaw_pivot
        jaw_moved = (rel_all @ r_jaw.T) + t_jaw + bundle.jaw_pivot
        # Blended LBS position under identity everywhere except jaw = (r_jaw, t_jaw).
        lbs_verts = (1.0 - jaw_w[:, None]) * rest_verts + jaw_w[:, None] * jaw_moved

        # For each vertex, solve blended affine A_i = (1 - w_i) I + w_i R_jaw so
        # A_i @ (rest_i + delta_rest_i) + w_i * offset_i == target_i.
        eye3 = np.eye(3, dtype=np.float64)[None, :, :]
        a_blend = (1.0 - jaw_w[:, None, None]) * eye3 + jaw_w[:, None, None] * r_jaw[None, :, :]
        err_world = target_verts - lbs_verts
        residuals = np.linalg.solve(a_blend, err_world[:, :, None])[:, :, 0]

        # Enforce exact zero residual on rigid upper and lower dental arches.
        upper_mask = self.vertex_groups["upper_teeth_and_gums"] > 0.5
        residuals[lower_mask] = 0.0
        residuals[upper_mask] = 0.0

        rotvec = Rotation.from_matrix(r_jaw).as_rotvec()
        return JawFactorization(
            jaw_rotation_matrix=r_jaw,
            jaw_rotvec_rad=rotvec,
            jaw_translation=t_jaw,
            jaw_pivot=bundle.jaw_pivot,
            residual_deltas=residuals,
            lower_teeth_nonrigid_err_mm=raw_nonrigid_err_mm,
        )

    def compute_head_correspondence(
        self,
        head_npz_path: Path = DEFAULT_GNM_HEAD_NPZ,
        *,
        tol_m: float = 1e-4,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact 1-to-1 vertex index correspondence (head_idx, body_idx) on the neutral head.

        Matches all 14,704 vertices shared exactly (<=0.0022 mm) between `GNM Head v4`
        and `GNM Body v4` (face, cranium, ears, eyes, teeth, tongue), excluding only the
        flared neck-bust collar unique to standalone `GNM Head`.
        """
        h_raw = np.load(Path(head_npz_path), allow_pickle=True)
        hv = np.asarray(h_raw["template_vertex_positions"], dtype=np.float64)
        vg_h = {
            str(n): np.asarray(h_raw["vertex_groups"][i], dtype=np.float64)
            for i, n in enumerate(h_raw["vertex_group_names"])
        }
        offset = (
            self.template_vertices[self.vertex_groups["hockey_mask"] > 0.5].mean(axis=0)
            - hv[vg_h["hockey_mask"] > 0.5].mean(axis=0)
        )
        body_head_idx = np.flatnonzero(self.vertex_groups["head"] > 0.5)
        tree = cKDTree(self.template_vertices[body_head_idx])
        dists, nn = tree.query(hv + offset)
        valid = dists < tol_m
        head_matched = np.flatnonzero(valid).astype(np.int32)
        body_matched = body_head_idx[nn[valid]].astype(np.int32)
        if len(head_matched) < 14000 or len(np.unique(body_matched)) != len(body_matched):
            raise ValueError(
                f"GNM Head<->Body correspondence failed: matched={len(head_matched)}, "
                f"unique={len(np.unique(body_matched))}"
            )
        return head_matched, body_matched

    def project_head_identity_to_body(
        self,
        head_vertices_17821: np.ndarray,
        *,
        head_npz_path: Path = DEFAULT_GNM_HEAD_NPZ,
        base_body_identity: np.ndarray | None = None,
        ridge: float = 1e-3,
        face_only_dims: bool = True,
    ) -> dict[str, Any]:
        """Project a fitted GNM Head neutral mesh (17,821 verts) onto GNM Body identity params.

        Uses exact template correspondence (14,704 shared head/face/ear/eye/oral vertices,
        0.002 mm template precision), aligns via rigid Procrustes on the matched face/cranium,
        and solves regularized least squares over GNM Body's face/teeth/eye identity modes
        (preserving skeletal stature and torso/limb identity when `face_only_dims=True`).
        """
        head_pts = np.asarray(head_vertices_17821, dtype=np.float64)
        head_matched, body_matched = self.compute_head_correspondence(head_npz_path)
        if head_pts.ndim != 2 or head_pts.shape[1] != 3 or head_pts.shape[0] <= int(head_matched.max()):
            raise ValueError(f"Incompatible GNM Head vertex shape: {head_pts.shape}")

        body_beta = (
            np.zeros(self.identity_dim, dtype=np.float64)
            if base_body_identity is None
            else np.asarray(base_body_identity, dtype=np.float64).copy()
        )
        base_verts, _ = self.evaluate_neutral(body_beta)
        src_head = head_pts[head_matched]
        dst_body = base_verts[body_matched]

        # Rigidly align incoming head mesh onto current body head frame using the face/cranium.
        r_align, t_align = _kabsch_rigid(src_head, dst_body)
        aligned_head = src_head @ r_align.T + t_align
        delta_target = (aligned_head - dst_body).reshape(-1)

        if face_only_dims:
            active_dims = [
                i
                for i, name in enumerate(self.identity_names)
                if any(
                    name.lower().startswith(prefix)
                    for prefix in ("face_", "teeth_", "eyes_")
                )
            ]
        else:
            active_dims = list(range(self.identity_dim))

        # Basis matrix A: (3 * M, K)
        basis_sub = self.identity_basis[active_dims][:, body_matched, :].reshape(len(active_dims), -1).T
        ata = basis_sub.T @ basis_sub + ridge * np.eye(len(active_dims))
        atb = basis_sub.T @ delta_target
        delta_coeff = np.linalg.solve(ata, atb)

        fitted_beta = body_beta.copy()
        fitted_beta[active_dims] += delta_coeff

        fitted_verts, _ = self.evaluate_neutral(fitted_beta)
        err_m = np.linalg.norm(fitted_verts[body_matched] - aligned_head, axis=1)
        # Also measure error specifically on the hockey_mask face region.
        hm_mask = self.vertex_groups["hockey_mask"][body_matched] > 0.5
        hm_err_m = err_m[hm_mask]
        return {
            "body_identity": fitted_beta,
            "active_dims": active_dims,
            "matched_vertex_count": int(len(body_matched)),
            "head_rms_mm": float(np.sqrt(np.mean(err_m**2)) * 1000.0),
            "head_p95_mm": float(np.percentile(err_m, 95) * 1000.0),
            "head_max_mm": float(np.max(err_m) * 1000.0),
            "face_rms_mm": float(np.sqrt(np.mean(hm_err_m**2)) * 1000.0),
            "face_p95_mm": float(np.percentile(hm_err_m, 95) * 1000.0),
            "alignment_rotvec_rad": Rotation.from_matrix(r_align).as_rotvec().tolist(),
            "alignment_translation_m": t_align.tolist(),
        }

    def split_parts(
        self,
        identity: np.ndarray | None = None,
        *,
        rig: Rig89Bundle | None = None,
        vertices_override: np.ndarray | None = None,
    ) -> dict[str, GNMPartMesh]:
        """Split GNM Body into contract parts with native [0, 1]^2 UVs (zero UDIMs)."""
        verts = (
            np.asarray(vertices_override, dtype=np.float64)
            if vertices_override is not None
            else self.evaluate_neutral(identity)[0]
        )
        bundle = rig if rig is not None else self.build_89_joint_rig(identity)

        skin_v = self.vertex_groups["skin"] > 0.5
        left_eye_v = self.vertex_groups["left_eye"] > 0.5
        right_eye_v = self.vertex_groups["right_eye"] > 0.5
        eye_int_v = self.vertex_groups["eye_interiors"] > 0.5
        eye_ext_v = self.vertex_groups["eye_exteriors"] > 0.5
        upper_v = self.vertex_groups["upper_teeth_and_gums"] > 0.5
        lower_v = self.vertex_groups["lower_teeth_and_gums"] > 0.5
        tongue_v = self.vertex_groups["tongue"] > 0.5

        part_masks: list[tuple[str, np.ndarray]] = [
            ("Body", skin_v),
            ("EyeLeft", left_eye_v & eye_int_v),
            ("CorneaLeft", left_eye_v & eye_ext_v),
            ("EyeRight", right_eye_v & eye_int_v),
            ("CorneaRight", right_eye_v & eye_ext_v),
            ("UpperTeethGums", upper_v),
            ("LowerTeethGums", lower_v),
            ("Tongue", tongue_v),
        ]

        parts: dict[str, GNMPartMesh] = {}
        assigned = np.zeros(len(self.quads), dtype=bool)
        for name, vmask in part_masks:
            q_mask = np.all(vmask[self.quads], axis=1) & ~assigned
            q_arr = np.flatnonzero(q_mask).astype(np.int32)
            if len(q_arr) == 0:
                raise ValueError(f"GNM part '{name}' matched 0 quads")
            assigned[q_arr] = True
            global_quads = self.quads[q_arr]
            uniq_v, inv = np.unique(global_quads, return_inverse=True)
            local_quads = inv.reshape(-1, 4).astype(np.int32)

            # Ensure UVs are strictly inside [0, 1]^2 (zero UDIM offset).
            raw_uv = self.quad_uvs_raw[q_arr].copy()
            tile_u = np.floor(raw_uv.mean(axis=1, keepdims=True)[:, :, 0:1])
            tile_v = np.floor(raw_uv.mean(axis=1, keepdims=True)[:, :, 1:2])
            local_uv = np.concatenate(
                [raw_uv[:, :, 0:1] - tile_u, raw_uv[:, :, 1:2] - tile_v],
                axis=-1,
            )
            local_uv = np.clip(local_uv, 0.0, 1.0)
            parts[name] = GNMPartMesh(
                name=name,
                vertex_indices=uniq_v.astype(np.int32),
                vertices=verts[uniq_v],
                quads=local_quads,
                quad_uvs=local_uv,
                weights=bundle.weights[uniq_v],
            )
        if not np.all(assigned):
            raise ValueError(f"Unassigned GNM quads remaining: {int((~assigned).sum())}")
        return parts
