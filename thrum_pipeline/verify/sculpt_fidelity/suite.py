"""Single-command Sculpt Fidelity Test Suite runner and 6-panel visual contact sheet generator.

Evaluates ANY sculpted 3D GLB (generic asset OR human head / full body) against calibrated
multi-view references (Photo, Camera-Space Normals, Relative Depth, Mask), explicitly
separating `solve` views from `holdout` views and producing:
- `scorecard.json`: structured 6-axis pass/fail fidelity scorecard
- `plate_<subject>_<view>.png`: 6-panel visual plate (Reference | Clay | Locked Outlines |
  Normal Error Heatmap | Depth Residual Heatmap | Checker Wipe)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ...receipts import atomic_write_json
from ..likeness.camera_solve import extract_foreground_mask
from .body_diagnostics import (
    audit_reference_normals,
    measure_detail_and_artifact_fidelity,
    measure_mesh_nyquist_by_region,
    render_detail_audit_plate,
)
from .metrics import (
    compare_scorecards,
    measure_contour_fidelity,
    measure_depth_fidelity,
    measure_normal_fidelity,
    measure_people_features,
    render_outline_overlay,
)
from .render_passes import render_glb_fidelity_passes


DEFAULT_GATES: dict[str, dict[str, float]] = {
    "head": {
        "solve_contour_med_mm": 1.0,
        "holdout_contour_med_mm": 1.6,
        "calibrated_normal_deg": 14.5,
        "depth_med_mm": 4.5,
        "front_glr729_med_mm": 1.5,
    },
    "whole_body": {
        "solve_contour_med_mm": 3.5,
        "holdout_contour_med_mm": 5.0,
        "calibrated_normal_deg": 16.0,
        "depth_med_mm": 8.0,
        "front_glr729_med_mm": 2.2,
    },
    "generic": {
        "solve_contour_med_mm": 2.5,
        "holdout_contour_med_mm": 4.0,
        "calibrated_normal_deg": 15.0,
        "depth_med_mm": 6.0,
    },
}


def _make_checker_wipe(ref_rgb: np.ndarray, clay_rgb: np.ndarray, tiles: int = 8) -> np.ndarray:
    h, w = clay_rgb.shape[:2]
    ref_rs = cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_AREA)
    yy, xx = np.indices((h, w))
    cell_y = max(1, h // tiles)
    cell_x = max(1, w // tiles)
    chk = ((yy // cell_y) + (xx // cell_x)) % 2 == 0
    return np.where(chk[..., None], ref_rs, clay_rgb).astype(np.uint8)


def _compose_six_panel_plate(
    panels: list[tuple[str, np.ndarray]],
    footer_lines: list[str],
    out_path: Path,
    *,
    panel_size: int = 448,
) -> Path:
    n = len(panels)
    pad = 8
    header_h = 26
    footer_h = 22 * len(footer_lines) + 18
    # Preserve native aspect ratio of the rendered panels (square stays 448x448, portrait 2:3 renders 299x448)
    ref_h, ref_w = panels[0][1].shape[:2] if panels else (panel_size, panel_size)
    if ref_h >= ref_w:
        panel_h = panel_size
        panel_w = max(180, int(round(panel_size * float(ref_w) / float(max(1, ref_h)))))
    else:
        panel_w = panel_size
        panel_h = max(180, int(round(panel_size * float(ref_h) / float(max(1, ref_w)))))
    total_w = n * panel_w + (n + 1) * pad
    total_h = header_h + panel_h + footer_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (18, 22, 26))
    draw = ImageDraw.Draw(canvas)

    for i, (label, img_arr) in enumerate(panels):
        x0 = pad + i * (panel_w + pad)
        y0 = header_h
        im = Image.fromarray(img_arr).resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0))
        draw.rectangle([x0, 2, x0 + panel_w, header_h - 2], fill=(28, 34, 40))
        draw.text((x0 + 8, 6), label, fill=(230, 236, 240))

    fy = header_h + panel_h + 10
    for j, line in enumerate(footer_lines):
        col = (120, 230, 170) if "PASS" in line else ((245, 115, 105) if "FAIL" in line else (210, 218, 226))
        draw.text((pad + 6, fy + j * 22), line, fill=col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def evaluate_sculpt_fidelity(
    subject_id: str,
    glb_path: Path,
    view_specs: list[dict[str, Any]],
    *,
    out_dir: Path,
    scope: str = "head",          # "head" | "whole_body" | "generic"
    asset_class: str = "human",   # "human" | "generic"
    render_res: int = 512,
    clay_samples: int = 16,
    hide_hair_for_bare_refs: bool = False,
    glr_preset: str = "vit_large",
    gates: dict[str, float] | None = None,
    baseline_scorecard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the complete 6-axis Sculpt Fidelity Test Suite on any GLB across calibrated views."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    active_gates = dict(DEFAULT_GATES.get(scope, DEFAULT_GATES["generic"]))
    if gates:
        active_gates.update(gates)

    # Render exact Clay + Camera-Space Normal + Metric Depth + Alpha Mask for every view
    render_out = render_glb_fidelity_passes(
        Path(glb_path),
        view_specs,
        out_dir / "passes",
        render_res=render_res,
        clay_samples=clay_samples,
        hide_hair_for_bare_refs=hide_hair_for_bare_refs,
    )

    view_results: dict[str, Any] = {}
    solve_contours: list[float] = []
    holdout_contours: list[float] = []
    cal_normals: list[float] = []
    depth_errs: list[float] = []
    gate_failures: list[str] = []

    mesh_nyquist: dict[str, Any] | None = (
        measure_mesh_nyquist_by_region(Path(glb_path), scope=scope)
        if scope in ("whole_body", "head")
        else None
    )
    detail_audit: dict[str, Any] | None = None
    ref_audit: dict[str, Any] | None = None
    detail_plate_path: str | None = None

    bottom_crop = 0.82 if scope == "head" else 1.0

    for vspec in view_specs:
        vname = str(vspec["view_name"])
        vkind = str(vspec.get("view_kind", "front"))
        role = "holdout" if bool(vspec.get("holdout", False)) else "solve"
        v_crop = float(vspec.get("bottom_crop_frac", bottom_crop))

        rpack = render_out["views"][vname]
        clay_rgb = rpack["clay_rgb"]
        ren_mask = rpack["mask"]
        ren_norm = rpack["normal_cam"]
        ren_depth = rpack["depth_m"]
        px_per_mm = float(rpack["camera_info"]["px_per_mm"])
        h, w = clay_rgb.shape[:2]

        # Load reference photo & mask
        ref_pil = Image.open(vspec["image_path"])
        ref_raw = np.asarray(ref_pil, dtype=np.uint8)
        ref_rgb_full = np.asarray(ref_pil.convert("RGB"), dtype=np.uint8)
        exp_mask = None
        if vspec.get("mask_path") and Path(vspec["mask_path"]).is_file():
            exp_mask = np.asarray(Image.open(vspec["mask_path"]).convert("L"), dtype=np.uint8)
        ref_mask_full = extract_foreground_mask(ref_raw, explicit_mask=exp_mask)

        ref_rgb = cv2.resize(ref_rgb_full, (w, h), interpolation=cv2.INTER_AREA)
        ref_mask = cv2.resize(ref_mask_full.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127

        # Axis 1: Contour fidelity
        contour_m = measure_contour_fidelity(ref_mask, ren_mask, px_per_mm=px_per_mm, bottom_crop_frac=v_crop)
        outline_img = render_outline_overlay(ref_rgb, ref_mask, ren_mask, bottom_crop_frac=v_crop)
        if role == "holdout":
            holdout_contours.append(contour_m["contour_med_mm"])
        else:
            solve_contours.append(contour_m["contour_med_mm"])

        # Axis 2: Normal fidelity (when reference normal map exists)
        normal_m: dict[str, Any] | None = None
        norm_heat = np.full((h, w, 3), [30, 38, 44], dtype=np.uint8)
        n_ref_rgb: np.ndarray | None = None
        if vspec.get("normal_path") and Path(vspec["normal_path"]).is_file():
            n_ref_rgb = np.asarray(Image.open(vspec["normal_path"]).convert("RGB"), dtype=np.uint8)
            normal_m, norm_heat = measure_normal_fidelity(
                n_ref_rgb, ren_norm, ref_mask, ren_mask, bottom_crop_frac=v_crop
            )
            if normal_m["valid_pixels"] >= 50:
                cal_normals.append(normal_m["calibrated_normal_deg"])

            # Regional high-frequency relief retention, mesh aliasing/sawtooth, paint-edge & hotspot audit
            if vkind == "front" and detail_audit is None:
                ref_audit = audit_reference_normals(ref_rgb, n_ref_rgb, ref_mask, px_per_mm=px_per_mm)
                detail_audit, d_maps = measure_detail_and_artifact_fidelity(
                    ref_rgb,
                    n_ref_rgb,
                    clay_rgb,
                    ren_norm,
                    ref_mask,
                    ren_mask,
                    px_per_mm=px_per_mm,
                    scope=scope,
                )
                if scope == "whole_body":
                    dp = render_detail_audit_plate(
                        subject_id,
                        ref_rgb,
                        n_ref_rgb,
                        clay_rgb,
                        d_maps["clay_normal_rgb"],
                        d_maps["defect_overlay_rgb"],
                        ref_mask,
                        detail_audit,
                        out_dir / f"plate_{subject_id}_detail_audit.png",
                        nyquist=mesh_nyquist,
                        ref_audit=ref_audit,
                    )
                    detail_plate_path = str(dp)

        # Axis 3: Depth fidelity (when reference depth map exists)
        depth_m: dict[str, Any] | None = None
        depth_heat = np.full((h, w, 3), [30, 38, 44], dtype=np.uint8)
        if vspec.get("depth_path") and Path(vspec["depth_path"]).is_file():
            d_ref_rgb = np.asarray(Image.open(vspec["depth_path"]).convert("RGB"), dtype=np.uint8)
            depth_m, depth_heat = measure_depth_fidelity(
                d_ref_rgb, ren_depth, ren_norm, ref_mask, ren_mask, bottom_crop_frac=v_crop
            )
            if depth_m["depth_confidence"] > 0.25:
                depth_errs.append(depth_m["depth_med_mm"])

        # Axis 4: People Specialist checks (optional)
        people_m: dict[str, Any] | None = None
        if asset_class == "human":
            people_m = measure_people_features(
                ref_rgb,
                clay_rgb,
                view_kind=vkind,
                px_per_mm=px_per_mm,
                ref_mask=ref_mask,
                ren_mask=ren_mask,
                glr_preset=glr_preset,
            )

        # Evaluate per-view gates
        v_fails: list[str] = []
        c_lim = active_gates["holdout_contour_med_mm"] if role == "holdout" else active_gates["solve_contour_med_mm"]
        if contour_m["contour_med_mm"] > c_lim:
            v_fails.append(f"contour {contour_m['contour_med_mm']:.2f}mm > {c_lim:.2f}mm")
        if normal_m is not None and normal_m["calibrated_normal_deg"] > active_gates["calibrated_normal_deg"]:
            v_fails.append(f"normal {normal_m['calibrated_normal_deg']:.1f}deg > {active_gates['calibrated_normal_deg']:.1f}deg")
        if depth_m is not None and depth_m["depth_confidence"] > 0.25 and depth_m["depth_med_mm"] > active_gates["depth_med_mm"]:
            v_fails.append(f"depth {depth_m['depth_med_mm']:.2f}mm > {active_gates['depth_med_mm']:.2f}mm")
        if (
            vkind == "front"
            and people_m is not None
            and people_m.get("glr_detected")
            and "front_glr729_med_mm" in active_gates
            and people_m["glr729_med_mm"] > active_gates["front_glr729_med_mm"]
        ):
            v_fails.append(f"front GLR {people_m['glr729_med_mm']:.2f}mm > {active_gates['front_glr729_med_mm']:.2f}mm")

        for f in v_fails:
            gate_failures.append(f"{vname} ({role}): {f}")

        # Compose 6-panel visual contact sheet
        checker = _make_checker_wipe(ref_rgb, clay_rgb)
        norm_str = f"Normal cal={normal_m['calibrated_normal_deg']:.1f}deg (raw {normal_m['normal_med_deg']:.1f}deg)" if normal_m else "Normal=n/a"
        depth_str = f"Depth med={depth_m['depth_med_mm']:.2f}mm (q={depth_m['depth_confidence']:.2f})" if depth_m else "Depth=n/a"
        ppl_str = ""
        if people_m and people_m.get("glr_detected"):
            ear_v = people_m.get("regions_mm", {}).get("ears", "n/a")
            ppl_str = f" | GLR729 med={people_m['glr729_med_mm']:.2f}mm (shape {people_m['glr729_shape_med_mm']:.2f}mm) | Ear={ear_v}mm"
        elif people_m and "profile_ear_relief" in people_m:
            ppl_str = f" | Profile Ear Relief={people_m['profile_ear_relief'].get('ear_relief_ratio', 'n/a')}"

        status_tag = "PASS" if not v_fails else f"FAIL ({'; '.join(v_fails)})"
        plate_path = _compose_six_panel_plate(
            [
                ("1. Reference", ref_rgb),
                ("2. Rendered Clay", clay_rgb),
                ("3. Outlines (Orange=Ref, Cyan=3D)", outline_img),
                ("4. Normal Error (0-35 deg)", norm_heat),
                ("5. Depth Residual (-10..+10 mm)", depth_heat),
                ("6. Checker Wipe", checker),
            ],
            [
                f"{subject_id} | view={vname} [{role}] | cam={rpack['camera_info']['camera_mode']} ({px_per_mm:.2f} px/mm) | IoU={contour_m['sil_iou']:.3f} | Contour med={contour_m['contour_med_mm']:.2f}mm p90={contour_m['contour_p90_mm']:.2f}mm",
                f"{norm_str} | {depth_str}{ppl_str}",
                f"GATE: {status_tag}",
            ],
            out_dir / f"plate_{subject_id}_{vname}.png",
        )

        view_results[vname] = {
            "role": role,
            "view_kind": vkind,
            "px_per_mm": round(px_per_mm, 4),
            "contour": contour_m,
            "normal": normal_m,
            "depth": depth_m,
            "people": people_m,
            "passed": len(v_fails) == 0,
            "failures": v_fails,
            "plate_path": str(plate_path),
        }

    # Axis 5: Mesh health check + Regional detail/sawtooth/hotspot audit
    geom = render_out["geometry"]
    if geom["non_finite_values"] > 0:
        gate_failures.append(f"geometry: {geom['non_finite_values']} non-finite vertices")
    if detail_audit is not None:
        for fl in detail_audit.get("flags", []):
            gate_failures.append(f"detail ({fl})")

    summary = {
        "solve_contour_med_mm": round(float(np.median(solve_contours)), 3) if solve_contours else None,
        "holdout_contour_med_mm": round(float(np.median(holdout_contours)), 3) if holdout_contours else None,
        "calibrated_normal_med_deg": round(float(np.median(cal_normals)), 2) if cal_normals else None,
        "depth_med_mm": round(float(np.median(depth_errs)), 2) if depth_errs else None,
        "detail_flags_count": len(detail_audit.get("flags", [])) if detail_audit else 0,
        "global_sawtooth_px_pct": detail_audit.get("global_sawtooth_px_pct") if detail_audit else None,
        "contour_max_spill_mm": detail_audit.get("contour_max_spill_mm") if detail_audit else None,
        "views_passed": sum(1 for v in view_results.values() if v["passed"]),
        "views_total": len(view_results),
        "all_gates_passed": len(gate_failures) == 0,
    }

    scorecard: dict[str, Any] = {
        "subject_id": subject_id,
        "glb_path": str(glb_path),
        "scope": scope,
        "asset_class": asset_class,
        "gates": active_gates,
        "geometry": geom,
        "mesh_nyquist": mesh_nyquist,
        "ref_audit": ref_audit,
        "detail_audit": detail_audit,
        "detail_plate_path": detail_plate_path,
        "summary": summary,
        "gate_failures": gate_failures,
        "views": view_results,
    }

    if baseline_scorecard is not None:
        scorecard["vs_baseline"] = compare_scorecards(scorecard, baseline_scorecard)

    atomic_write_json(out_dir / f"scorecard_{subject_id}.json", scorecard)
    return scorecard
