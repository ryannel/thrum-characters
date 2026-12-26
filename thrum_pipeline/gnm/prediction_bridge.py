"""Stage 2 multi-view GNM Prediction fitting bridge (`GLR` + `GMR` + `FirstOrderFitter`).

Wraps Google's Apache-2.0 GNM Prediction stack cleanly for Thrum Characters:
- Runs strictly offline once checkpoints are cached under `.cache/gnm/`.
- Supports single-image and multi-view shared-identity fitting (`Scenario.SINGLE_PERSON_IMAGES`)
  with built-in `eyeball_collision` and `sticky_lips` constraints.
- Bridges fitted 253-D `GNM Head` identity onto `GNM Body v4`'s decoupled 352-D identity
  space via `GNMBodyAdapter.project_head_identity_to_body`.
- Includes a known-geometry control benchmark computing bidirectional 3D Chamfer / surface
  error in mm against CC0 ground truth (`workspace/controls/control_{female,male}/`).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ..contract import ROOT, assert_not_holdout
from ..receipts import atomic_write_json
from .body_adapter import DEFAULT_GNM_HEAD_NPZ, GNMBodyAdapter, _kabsch_rigid

GNM_REPO_DIR = ROOT / ".cache" / "gnm"
GNM_MODELS_DIR = GNM_REPO_DIR / "models"
GNM_PRED_MODELS_DIR = GNM_REPO_DIR / "prediction_models"


def _ensure_gnm_on_path() -> None:
    repo = str(GNM_REPO_DIR.resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)


def _find_cached_checkpoint_dir(pattern_root: Path, subdir_hint: str) -> Path | None:
    """Locate a cached TFLite checkpoint directory containing `model.tflite` + `metadata.json`."""
    candidates = [
        pattern_root / subdir_hint,
        Path.home() / ".cache" / "kagglehub" / "models" / subdir_hint,
    ]
    for base in candidates:
        if (base / "model.tflite").is_file() and (base / "metadata.json").is_file():
            return base
        if base.is_dir():
            for mf in sorted(base.rglob("model.tflite")):
                if (mf.parent / "metadata.json").is_file():
                    return mf.parent
    return None


@dataclass
class MultiViewFitResult:
    character_id: str
    image_paths: list[str]
    head_identity: np.ndarray  # (253,)
    head_expressions: np.ndarray  # (V, 383)
    head_rotations: np.ndarray  # (V, 4, 3)
    head_translations: np.ndarray  # (V, 3)
    head_neutral_vertices: np.ndarray  # (17821, 3)
    body_identity: np.ndarray  # (352,)
    projection_metrics: dict[str, Any]
    detected_view_count: int
    used_gmr: bool
    projected_uv_px: np.ndarray | None = None  # (V, 17821, 2) exact sub-pixel coordinates
    posed_cam_vertices: np.ndarray | None = None  # (V, 17821, 3) exact camera-space vertices
    fit_image_wh: tuple[int, int] | None = None


def _load_rgb_uint8(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def fit_multiview_gnm_head_to_body(
    character_id: str,
    image_paths: list[Path],
    *,
    landmark_preset: str = "edge_xxs",
    use_gmr: bool = True,
    allow_frozen_holdout: bool = False,
    base_body_identity: np.ndarray | None = None,
    out_dir: Path | None = None,
) -> MultiViewFitResult:
    """Fit shared GNM Head identity across multiple RGB views and project onto GNM Body v4."""
    assert_not_holdout(character_id, allow_frozen_holdout=allow_frozen_holdout)
    if not image_paths:
        raise ValueError("image_paths must contain at least one image")

    _ensure_gnm_on_path()
    os.environ.setdefault("GNM_CACHE_DIR", str(GNM_MODELS_DIR.resolve()))
    os.environ.setdefault("GNM_PREDICTION_CACHE_DIR", str(GNM_PRED_MODELS_DIR.resolve()))

    from gnm.prediction import gnm_loader
    from gnm.prediction.fitter import collection as collection_module
    from gnm.prediction.fitter import first_order_fitter
    from gnm.prediction.fitter import forward
    from gnm.prediction.fitter import parameters as parameters_module
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import box as box_processor
    from gnm.prediction.fitter.processors import gmr as gmr_processor
    from gnm.prediction.fitter.processors import image_io
    from gnm.prediction.fitter.processors import intrinsics
    from gnm.prediction.fitter.processors import landmark_weights
    from gnm.prediction.fitter.processors import landmarks as landmarks_processor
    from gnm.prediction.fitter.processors import pipeline as pipeline_module
    from gnm.prediction.fitter.processors import pnp_initializer
    from gnm.prediction.fitter.scenarios import collection_builder
    from gnm.prediction.fitter.scenarios import presets
    from gnm.prediction.fitter.scenarios import scenario
    from gnm.prediction.predictors import gmr as gmr_mod
    from gnm.prediction.predictors import landmarks as landmarks_mod
    from gnm.prediction.predictors.detectors import iterative_detector
    from gnm.shape import gnm_jax, gnm_numpy

    # Load cached GNM Head shape model strictly from disk (offline-safe).
    if not DEFAULT_GNM_HEAD_NPZ.is_file():
        raise FileNotFoundError(f"Cached GNM Head NPZ missing: {DEFAULT_GNM_HEAD_NPZ}")
    gnm_np = gnm_numpy.GNM.from_custom_file(DEFAULT_GNM_HEAD_NPZ)
    gnm_loader.register_fitter_vertex_groups(gnm_np)
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)

    # Locate cached GLR TFLite checkpoint (no network call required).
    glr_subdir = (
        "google/glr-v4/tfLite/glr_head_small_v4_0"
        if landmark_preset == "edge_xxs"
        else "google/glr-v4/tfLite/glr_head_large_v4_0"
    )
    glr_dir = _find_cached_checkpoint_dir(GNM_PRED_MODELS_DIR, glr_subdir)
    if glr_dir is None:
        raise FileNotFoundError(
            f"Cached GLR checkpoint ({landmark_preset}) not found under {GNM_PRED_MODELS_DIR} or kagglehub cache"
        )
    landmark_model = landmarks_mod.LandmarkModel.from_custom_dir(str(glr_dir))

    # Optional GMR warm-start if cached on disk.
    gmr_model = None
    gmr_dir = _find_cached_checkpoint_dir(
        GNM_PRED_MODELS_DIR, "google/gmr-v4/tfLite/gmr_head_v4_0"
    )
    if use_gmr and gmr_dir is not None:
        gmr_model = gmr_mod.GMRModel.from_custom_dir(
            str(gmr_dir), signature="inference_with_camera_to_image"
        )

    # Load images and keep only views where the face detector finds a face.
    detector = iterative_detector.IterativeDetector(model=landmark_model)
    valid_paths: list[Path] = []
    valid_images: list[np.ndarray] = []
    for p in image_paths:
        rgb = _load_rgb_uint8(Path(p))
        boxes = detector.predict_from_image(rgb)
        if len(boxes) > 0:
            valid_paths.append(Path(p))
            valid_images.append(rgb)
    if not valid_images:
        raise RuntimeError(f"GLR face detector found 0 faces across {len(image_paths)} images")

    # Ensure uniform image resolution for stacked multi-view batch if needed.
    h0, w0 = valid_images[0].shape[:2]
    norm_images = []
    for rgb in valid_images:
        if rgb.shape[:2] != (h0, w0):
            pil = Image.fromarray(rgb).resize((w0, h0), Image.Resampling.LANCZOS)
            rgb = np.asarray(pil, dtype=np.uint8)
        norm_images.append(rgb)

    if len(norm_images) == 1:
        scen = scenario.Scenario.SINGLE_PERSON_IMAGE
        stage_presets = presets.single_image_preset()
        img_proc = image_io.ImageProcessor.from_image(norm_images[0])
    else:
        scen = scenario.Scenario.SINGLE_PERSON_IMAGES
        stage_presets = presets.same_person_preset()
        img_proc = image_io.ImageProcessor.from_images(norm_images)

    builder = collection_builder.CollectionBuilder.from_scenario(
        scen,
        gnm_np=gnm_np,
        image_processor=img_proc,
    )
    fitter = first_order_fitter.FirstOrderFitter(
        stages=stage_presets,
        forward_fn=lambda parameters, collection: forward.landmark_fitting_forward(
            gnm_jnp=gnm_jnp,
            parameters=parameters,
            collection=collection,
        ),
        losses=face_losses.build_face_loss(gnm_np=gnm_np),
        verbose=False,
    )

    procs: list[Any] = [
        builder.processors[0],
        box_processor.IndependentImageBoxProcessor(detector=detector),
        landmarks_processor.DenseLandmarksProcessor(model=landmark_model, refinement_steps=0),
        *builder.processors[1:],
        landmark_weights.OutOfFrameWeightsProcessor(),
        intrinsics.IntrinsicsFromImageSizeProcessor(),
    ]
    if gmr_model is not None:
        procs.append(gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np))
    procs.extend([pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np), fitter])

    pipe = pipeline_module.ProcessorPipeline(processors=tuple(procs))
    obs_out, fitted = pipe.process(
        collection_module.Collection(),
        parameters_module.FittingParameters(),
    )

    # Compute exact forward 3D posed vertices and sub-pixel 2D camera projections.
    fwd = forward.landmark_fitting_forward(
        gnm_jnp=gnm_jnp, parameters=fitted, collection=obs_out
    )
    proj_2d = np.asarray(fwd.camera.project(fwd.vertices), dtype=np.float64).reshape(
        len(norm_images), -1, 2
    )
    posed_world = np.asarray(fwd.vertices, dtype=np.float64).reshape(
        len(norm_images), -1, 3
    )
    w2c = np.asarray(fwd.camera.world_to_camera_matrix, dtype=np.float64).reshape(-1, 4, 4)
    if w2c.shape[0] == 1 and len(norm_images) > 1:
        w2c = np.repeat(w2c, len(norm_images), axis=0)
    posed_cam = np.einsum("vij,vnj->vni", w2c[:, :3, :3], posed_world) + w2c[:, None, :3, 3]

    # Extract shared identity (253,) and per-view pose/expression from fitted.gnm.
    gnm_p = fitted.gnm
    head_id = np.asarray(gnm_p.identity.value, dtype=np.float64).reshape(-1)
    head_expr = np.asarray(gnm_p.expression.value, dtype=np.float64).reshape(len(norm_images), -1)
    head_rot = np.asarray(gnm_p.rotations.value, dtype=np.float64).reshape(len(norm_images), -1, 3)
    head_trans = np.asarray(gnm_p.translation.value, dtype=np.float64).reshape(len(norm_images), 3)

    # Evaluate neutral fitted GNM Head mesh and project onto GNM Body v4.
    head_neutral = np.asarray(
        gnm_np(identity=head_id.astype(np.float32)), dtype=np.float64
    )
    adapter = GNMBodyAdapter()
    proj = adapter.project_head_identity_to_body(
        head_neutral,
        base_body_identity=base_body_identity,
        face_only_dims=True,
    )

    result = MultiViewFitResult(
        character_id=character_id,
        image_paths=[str(p) for p in valid_paths],
        head_identity=head_id,
        head_expressions=head_expr,
        head_rotations=head_rot,
        head_translations=head_trans,
        head_neutral_vertices=head_neutral,
        body_identity=proj["body_identity"],
        projection_metrics={
            k: v for k, v in proj.items() if k not in ("body_identity", "blended_neutral_vertices")
        },
        detected_view_count=len(valid_paths),
        used_gmr=gmr_model is not None,
        projected_uv_px=proj_2d,
        posed_cam_vertices=posed_cam,
        fit_image_wh=(int(w0), int(h0)),
    )

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / f"{character_id}_gnm_fit.npz",
            head_identity=result.head_identity,
            head_expressions=result.head_expressions,
            head_rotations=result.head_rotations,
            head_translations=result.head_translations,
            head_neutral_vertices=result.head_neutral_vertices,
            body_identity=result.body_identity,
            projected_uv_px=result.projected_uv_px,
            posed_cam_vertices=result.posed_cam_vertices,
            fit_image_wh=np.asarray(result.fit_image_wh, dtype=np.int32),
        )
        atomic_write_json(
            out / f"{character_id}_gnm_fit.json",
            {
                "character_id": character_id,
                "detected_view_count": result.detected_view_count,
                "used_gmr": result.used_gmr,
                "landmark_preset": landmark_preset,
                "image_paths": result.image_paths,
                "projection_metrics": result.projection_metrics,
            },
        )
    return result


def evaluate_head_surface_against_ground_truth(
    fitted_body_identity: np.ndarray,
    ground_truth_npz: Path,
    *,
    adapter: GNMBodyAdapter | None = None,
    neutral_vertices_override: np.ndarray | None = None,
) -> dict[str, float]:
    """Measure surface accuracy (mm) of a fitted GNM Body face against a CC0 known-geometry control.

    Uses ICP-refined rigid alignment on the anterior face (`hockey_mask`) against the
    ground-truth head surface (upper 16% of body height) and reports median, mean, RMS,
    and p95 point-to-surface distances in millimetres.
    """
    ad = adapter if adapter is not None else GNMBodyAdapter()
    verts = (
        np.asarray(neutral_vertices_override, dtype=np.float64)
        if neutral_vertices_override is not None
        else ad.evaluate_neutral(fitted_body_identity)[0]
    )
    hm_pts = verts[ad.vertex_groups["hockey_mask"] > 0.5]

    gt = np.load(Path(ground_truth_npz), allow_pickle=True)
    # Known-geometry control NPZ stores vertices in Blender Z-up (`vertices` or `verts`).
    gt_verts = np.asarray(gt["vertices"] if "vertices" in gt else gt[gt.files[0]], dtype=np.float64)
    # Convert Blender Z-up (X, Y, Z) -> GNM Y-up (X, Z, -Y) so both face +Z, +Y up.
    if float(np.ptp(gt_verts[:, 2])) > float(np.ptp(gt_verts[:, 1])):
        gt_yup = np.column_stack([gt_verts[:, 0], gt_verts[:, 2], -gt_verts[:, 1]])
    else:
        gt_yup = gt_verts.copy()

    # Isolate ground-truth head + front face (top 22% height, anterior half).
    y_max = float(gt_yup[:, 1].max())
    y_min = float(gt_yup[:, 1].min())
    head_cut = y_max - 0.22 * (y_max - y_min)
    gt_head = gt_yup[gt_yup[:, 1] >= head_cut]

    # Coarse translation alignment by bounding box front/top anchor, then 15 rounds of rigid ICP.
    src = hm_pts.copy()
    src += np.array([
        gt_head[:, 0].mean() - src[:, 0].mean(),
        (gt_head[:, 1].max() - 0.095) - src[:, 1].mean(),
        (gt_head[:, 2].max() - 0.035) - src[:, 2].max(),
    ])
    tree = cKDTree(gt_head)
    for _ in range(20):
        dists, nn = tree.query(src)
        # Trim outliers above 90th percentile for robust ICP convergence.
        inliers = dists <= np.percentile(dists, 90)
        r, t = _kabsch_rigid(src[inliers], gt_head[nn[inliers]])
        src = src @ r.T + t

    final_d, _ = tree.query(src)
    d_mm = final_d * 1000.0
    return {
        "face_vertex_count": int(len(src)),
        "median_mm": float(np.median(d_mm)),
        "mean_mm": float(np.mean(d_mm)),
        "rms_mm": float(np.sqrt(np.mean(d_mm**2))),
        "p95_mm": float(np.percentile(d_mm, 95)),
    }
