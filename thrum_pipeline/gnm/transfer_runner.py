"""Frozen end-to-end Stage 2 + Stage 5 GNM Body v4 transfer runner.

Runs the exact same frozen code (`fit_multiview_gnm_head_to_body` +
`build_gnm_appearance_pack` + optional Cycles moving-light verification sheet)
across arbitrary development characters with zero per-subject hand-tuning and
strict holdout enforcement (`assert_not_holdout`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..appearance.gnm_appearance import build_gnm_appearance_pack
from ..appearance.gnm_render_verify import render_gnm_appearance_sheet
from ..contract import assert_not_holdout, load_contract, validate_stage_manifest
from ..receipts import atomic_write_json, sha256_file
from .prediction_bridge import fit_multiview_gnm_head_to_body


def run_character_gnm_stage2_stage5(
    character_id: str,
    image_paths: list[Path],
    *,
    out_dir: Path,
    landmark_preset: str = "edge_xxs",
    use_gmr: bool = True,
    skin_size: int = 2048,
    eye_size: int = 1024,
    oral_size: int = 1024,
    iris_rgb_outer: tuple[float, float, float] = (0.14, 0.09, 0.06),
    iris_rgb_inner: tuple[float, float, float] = (0.34, 0.22, 0.12),
    render_verify_sheet: bool = True,
    verify_res: int = 512,
    verify_samples: int = 32,
    allow_frozen_holdout: bool = False,
) -> dict[str, Any]:
    """Execute frozen Stage 2 (GNM Prediction) + Stage 5 (Delit Appearance) for one character."""
    assert_not_holdout(character_id, allow_frozen_holdout=allow_frozen_holdout)
    out = Path(out_dir)
    fit_dir = out / "fit"
    tex_dir = out / "textures"
    fit_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)

    fit_npz = fit_dir / f"{character_id}_gnm_fit.npz"
    fit_json = fit_dir / f"{character_id}_gnm_fit.json"
    if fit_npz.is_file() and fit_json.is_file():
        fit_meta = json.loads(fit_json.read_text(encoding="utf-8"))
        d = np.load(fit_npz, allow_pickle=True)
        body_id = np.asarray(d["body_identity"], dtype=np.float64)
        used_images = [Path(p) for p in fit_meta["image_paths"]]
    else:
        res = fit_multiview_gnm_head_to_body(
            character_id,
            image_paths,
            landmark_preset=landmark_preset,
            use_gmr=use_gmr,
            allow_frozen_holdout=allow_frozen_holdout,
            out_dir=fit_dir,
        )
        fit_meta = json.loads(fit_json.read_text(encoding="utf-8"))
        body_id = res.body_identity
        used_images = [Path(p) for p in res.image_paths]

    appearance_manifest = build_gnm_appearance_pack(
        character_id,
        fit_npz_path=fit_npz,
        image_paths=used_images,
        out_dir=tex_dir,
        skin_size=skin_size,
        eye_size=eye_size,
        oral_size=oral_size,
        iris_rgb_outer=iris_rgb_outer,
        iris_rgb_inner=iris_rgb_inner,
    )

    sheet_path: Path | None = None
    if render_verify_sheet:
        sheet_path = render_gnm_appearance_sheet(
            character_id,
            body_identity=body_id,
            tex_dir=tex_dir,
            out_dir=out / "verify_renders",
            res=verify_res,
            samples=verify_samples,
        )

    # Emit contract-validated stage manifest with relative POSIX paths & 64-hex SHA-256 digests.
    contract = load_contract()
    outputs: dict[str, str] = {
        f"fit/{fit_npz.name}": sha256_file(fit_npz),
        f"fit/{fit_json.name}": sha256_file(fit_json),
        "textures/appearance_manifest.json": sha256_file(tex_dir / "appearance_manifest.json"),
    }
    for fname, info in appearance_manifest["textures"].items():
        outputs[f"textures/{fname}"] = info["sha256"]
    if sheet_path is not None and sheet_path.is_file():
        outputs[f"verify_renders/{sheet_path.name}"] = sha256_file(sheet_path)

    inputs = {f"input_view_{i}_{p.name}": sha256_file(p) for i, p in enumerate(used_images)}
    stage_manifest = {
        "contract_version": contract["contract_version"],
        "character_id": character_id,
        "stage": "stage2_stage5_gnm",
        "topology_version": "gnm_body_v4_89j",
        "inputs": inputs,
        "outputs": outputs,
    }
    validate_stage_manifest(stage_manifest)
    atomic_write_json(out / "stage.json", stage_manifest)

    return {
        "character_id": character_id,
        "fit": fit_meta,
        "appearance": appearance_manifest,
        "sheet": str(sheet_path) if sheet_path else None,
        "stage_manifest": str(out / "stage.json"),
    }
