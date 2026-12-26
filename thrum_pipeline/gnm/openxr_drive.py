"""Stage 4 bidirectional GNM <-> OpenXR (68-channel) driver using LiteRT (zero TensorFlow).

Converts between:
- GNM 383-D PCA facial expression space (shared identically between GNM Head & GNM Body)
- 68 standard OpenXR facial blendshapes (`XR_ANDROID_face_tracking`)
- Rigid TMJ `jaw` rotation + inverse-jaw residual vertex deltas on the 89-joint GNM Body rig.

Runs 100% locally and offline using cached `.cache/gnm/models/` weights and `ai_edge_litert`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import ROOT
from .body_adapter import (
    DEFAULT_GNM_HEAD_NPZ,
    GNMBodyAdapter,
    JawFactorization,
    Rig89Bundle,
)

DEFAULT_OPENXR_HEAD_NPZ = ROOT / ".cache" / "gnm" / "models" / "gnm_openxr_head_v4.npz"
DEFAULT_OPENXR_MAPPER_DIR = (
    ROOT
    / ".cache"
    / "gnm"
    / "models"
    / "mappers"
    / "openxr"
    / "kaggle"
    / "v4_0"
    / "tflite"
    / "gnm_head_pca_to_openxr"
)


class OpenXRBodyDriver:
    """Bidirectional 383-D GNM PCA <-> 68-D OpenXR expression driver for GNM Body v4."""

    def __init__(
        self,
        *,
        mapper_dir: Path = DEFAULT_OPENXR_MAPPER_DIR,
        head_npz_path: Path = DEFAULT_GNM_HEAD_NPZ,
        openxr_head_npz_path: Path = DEFAULT_OPENXR_HEAD_NPZ,
        ridge: float = 1e-4,
    ) -> None:
        self.mapper_dir = Path(mapper_dir)
        self.head_npz_path = Path(head_npz_path)
        self.openxr_head_npz_path = Path(openxr_head_npz_path)
        self.ridge = float(ridge)

        meta_path = self.mapper_dir / "metadata.json"
        tflite_path = self.mapper_dir / "model.tflite"
        if not meta_path.is_file() or not tflite_path.is_file():
            raise FileNotFoundError(
                f"Cached OpenXR mapper files missing in {self.mapper_dir} "
                "(expected metadata.json and model.tflite)"
            )
        self.metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.openxr_names: tuple[str, ...] = tuple(
            str(x) for x in self.metadata["output_expression_names"]
        )
        self._tflite_path = tflite_path
        self._interpreter = None
        self._openxr_to_pca_matrix: np.ndarray | None = None  # (68, 383)
        self._openxr_head_names: tuple[str, ...] | None = None

    def _get_interpreter(self):
        if self._interpreter is None:
            from ai_edge_litert import interpreter as litert

            interp = litert.Interpreter(model_path=str(self._tflite_path), num_threads=2)
            interp.allocate_tensors()
            self._interpreter = interp
        return self._interpreter

    def pca_to_openxr(self, expression_pca: np.ndarray) -> np.ndarray:
        """Map `(..., 383)` GNM PCA expression vectors to `(..., 68)` OpenXR weights in `[0, 1]`."""
        arr = np.asarray(expression_pca, dtype=np.float32)
        if arr.ndim < 1:
            raise ValueError(f"Expected >=1D array, got {arr.shape}")
        leading = arr.shape[:-1]
        flat = arr.reshape(-1, arr.shape[-1])

        interp = self._get_interpreter()
        in_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]
        in_dim = int(in_det["shape"][-1])
        if flat.shape[-1] < in_dim:
            raise ValueError(f"Expected at least {in_dim} PCA dims, got {flat.shape[-1]}")
        x_in = np.ascontiguousarray(flat[:, :in_dim], dtype=np.float32)

        # Evaluate frame-by-frame or dynamic batch depending on signature.
        sig = tuple(int(v) for v in in_det.get("shape_signature", in_det["shape"]))
        if sig[0] == -1 and len(x_in) > 1:
            if tuple(int(v) for v in in_det["shape"]) != x_in.shape:
                interp.resize_tensor_input(in_det["index"], list(x_in.shape))
                interp.allocate_tensors()
                in_det = interp.get_input_details()[0]
                out_det = interp.get_output_details()[0]
            interp.set_tensor(in_det["index"], x_in)
            interp.invoke()
            out = np.asarray(interp.get_tensor(out_det["index"]), dtype=np.float32).copy()
        else:
            outputs = []
            for i in range(len(x_in)):
                row = x_in[i : i + 1]
                if tuple(int(v) for v in interp.get_input_details()[0]["shape"]) != row.shape:
                    interp.resize_tensor_input(in_det["index"], list(row.shape))
                    interp.allocate_tensors()
                interp.set_tensor(in_det["index"], row)
                interp.invoke()
                outputs.append(np.asarray(interp.get_tensor(out_det["index"]), dtype=np.float32)[0].copy())
            out = np.stack(outputs, axis=0)

        return out.reshape(*leading, out.shape[-1])

    def _ensure_openxr_to_pca_matrix(self) -> np.ndarray:
        """Build exact regularized least-squares matrix `(68, 383)` from GNM Head & OpenXR Head."""
        if self._openxr_to_pca_matrix is not None:
            return self._openxr_to_pca_matrix
        if not self.head_npz_path.is_file() or not self.openxr_head_npz_path.is_file():
            raise FileNotFoundError(
                f"Expected cached {self.head_npz_path} and {self.openxr_head_npz_path}"
            )
        pca_raw = np.load(self.head_npz_path, allow_pickle=True)
        oxr_raw = np.load(self.openxr_head_npz_path, allow_pickle=True)

        # Both share identical 17,821-vertex GNM Head topology.
        pca_basis = np.asarray(pca_raw["expression_basis"], dtype=np.float64)  # (383, V, 3)
        oxr_basis = np.asarray(oxr_raw["expression_basis"], dtype=np.float64)  # (68, V, 3)
        oxr_names = tuple(str(x) for x in oxr_raw["expression_names"])
        if pca_basis.shape[1:] != oxr_basis.shape[1:]:
            raise ValueError(
                f"Vertex shape mismatch between PCA head {pca_basis.shape} and OpenXR head {oxr_basis.shape}"
            )

        # Reorder OpenXR basis rows to match mapper `self.openxr_names` ordering if needed.
        name_to_idx = {name: i for i, name in enumerate(oxr_names)}
        perm = [name_to_idx[name] for name in self.openxr_names]
        oxr_ordered = oxr_basis[perm]
        self._openxr_head_names = self.openxr_names

        # Solve min_M || B_pca^T M^T - B_oxr^T ||_F^2 + ridge ||M||_F^2
        # B_pca_flat: (383, 3V), B_oxr_flat: (68, 3V)
        b_pca = pca_basis.reshape(pca_basis.shape[0], -1)
        b_oxr = oxr_ordered.reshape(oxr_ordered.shape[0], -1)
        gram = b_pca @ b_pca.T + self.ridge * np.eye(b_pca.shape[0])
        cross = b_pca @ b_oxr.T  # (383, 68)
        m_t = np.linalg.solve(gram, cross)  # (383, 68)
        self._openxr_to_pca_matrix = m_t.T.astype(np.float64)  # (68, 383)
        return self._openxr_to_pca_matrix

    def openxr_to_pca(self, openxr_weights: np.ndarray) -> np.ndarray:
        """Map `(..., 68)` OpenXR blendshape weights to `(..., 383)` GNM PCA expression vectors."""
        arr = np.asarray(openxr_weights, dtype=np.float64)
        if arr.ndim < 1 or arr.shape[-1] != len(self.openxr_names):
            raise ValueError(
                f"Expected trailing dimension {len(self.openxr_names)}, got {arr.shape}"
            )
        mat = self._ensure_openxr_to_pca_matrix()  # (68, 383)
        return (arr @ mat).astype(np.float32)

    def make_openxr_vector(self, named_weights: dict[str, float]) -> np.ndarray:
        """Build a 68-channel OpenXR vector from `{blendshape_name: weight}`."""
        vec = np.zeros(len(self.openxr_names), dtype=np.float32)
        idx_map = {n: i for i, n in enumerate(self.openxr_names)}
        for name, val in named_weights.items():
            if name not in idx_map:
                raise KeyError(f"Unknown OpenXR blendshape '{name}'")
            vec[idx_map[name]] = float(val)
        return vec

    def openxr_to_body_frame(
        self,
        openxr_weights: np.ndarray,
        adapter: GNMBodyAdapter,
        *,
        identity: np.ndarray | None = None,
        rig: Rig89Bundle | None = None,
    ) -> dict[str, Any]:
        """Drive a single GNM Body frame from 68 OpenXR blendshapes with rigid TMJ jaw."""
        pca_expr = self.openxr_to_pca(openxr_weights)
        jf: JawFactorization = adapter.factorize_jaw_from_expression(
            pca_expr, identity=identity, rig=rig
        )
        return {
            "pca_expression": pca_expr,
            "jaw_factorization": jf,
        }
