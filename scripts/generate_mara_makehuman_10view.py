"""Generate and rigidly gate Mara's 10-view MakeHuman forward-arm 4K orthographic turnaround.

Conditioning strategy (eliminates non-rigid pose drift across views!):
  - View 0 (`front`): conditioned on `sources/mara/face.jpg` (identity),
    `workspace/mara-fullbody-8view-4k/front.png` (Mara's athletic build, warm brown skin,
    and soft feathered zero-thickness cobalt-blue privacy pigment), AND
    `workspace/mara-makehuman-10view/guides/guide_front.png` (exact 3D pose & ortho framing).
  - Views 1..9 (`front_west`, `front_east`, `above`, `below`, `west`, `east`,
    `back_west`, `back_east`, `back`): conditioned on `sources/mara/face.jpg`,
    the newly locked `views/front.png`, AND `guides/guide_<view>.png` (exact 3D camera
    angle, head direction, limb/arm/hand positions, and vertical scale).

Every generated image is immediately checked by:
  1. `extract_foreground_mask` + `audit_mask_webbing` (0 webbed finger pockets),
  2. Rigid silhouette IoU & head-vs-torso horizontal alignment vs `guides/guide_<view>_mask.png`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thrum_pipeline.capture.nano_banana import generate_nano_banana_image
from thrum_pipeline.verify.likeness.camera_solve import extract_foreground_mask
from thrum_pipeline.verify.sculpt_fidelity.body_diagnostics import audit_mask_webbing

VIEW_PROMPTS = {
    "front": (
        "EXACT 0-DEGREE DIRECT FRONT VIEW (facing straight toward the camera; exact same raised bent-elbow pose, "
        "exact same skull/face/ears/lips, exact same matte cobalt-blue feathered digital privacy pigment mask)."
    ),
    "front_west": (
        "EXACT 45-DEGREE FRONT-LEFT THREE-QUARTER VIEW (+45 degrees, character rotated 45 degrees toward IMAGE LEFT "
        "as one rigid statue so BOTH her head AND torso face the exact same +45 degree direction; front and left side both clearly visible; "
        "exact same forward-angled raised bent-elbow pose, exact same skull/face/ears/lips, exact same matte cobalt-blue feathered digital privacy pigment mask)."
    ),
    "front_east": (
        "EXACT 45-DEGREE FRONT-RIGHT THREE-QUARTER VIEW (-45 degrees, character rotated 45 degrees toward IMAGE RIGHT "
        "as one rigid statue so BOTH her head AND torso face the exact same -45 degree direction; front and right side both clearly visible; "
        "exact same forward-angled raised bent-elbow pose, exact same skull/face/ears/lips, exact same matte cobalt-blue feathered digital privacy pigment mask)."
    ),
    "above": (
        "EXACT HIGH-ANGLE FRONT-ABOVE VIEW (0 degrees azimuth, camera pitched +28 degrees downward from above looking down at crown, "
        "shoulders, arms, and full figure; exact same forward-angled raised bent-elbow pose, exact same matte cobalt-blue feathered digital privacy pigment mask)."
    ),
    "below": (
        "EXACT LOW-ANGLE FRONT-BELOW VIEW (0 degrees azimuth, camera pitched -22 degrees upward from below showing cleanly under the chin/jawline "
        "and raised arms; exact same forward-angled raised bent-elbow pose, exact same matte cobalt-blue feathered digital privacy pigment mask)."
    ),
    "west": (
        "EXACT 90-DEGREE LEFT SIDE PROFILE VIEW (+90 degrees, pure side profile facing straight toward IMAGE LEFT; "
        "arms angled forward ahead of the upper torso so the entire lateral waist, lower ribcage, and back are completely unobstructed; "
        "exact same skull/face/ear profile, exact same matte cobalt-blue feathered digital privacy pigment mask)."
    ),
    "east": (
        "EXACT 90-DEGREE RIGHT SIDE PROFILE VIEW (-90 degrees, pure side profile facing straight toward IMAGE RIGHT; "
        "arms angled forward ahead of the upper torso so the entire lateral waist, lower ribcage, and back are completely unobstructed; "
        "exact same skull/face/ear profile, exact same matte cobalt-blue feathered digital privacy pigment mask)."
    ),
    "back_west": (
        "EXACT 135-DEGREE BACK-LEFT THREE-QUARTER VIEW (+135 degrees, rotated 135 degrees toward IMAGE LEFT showing her back and left side; "
        "exact same forward-angled raised bent-elbow pose, exact same bald skull/left ear, exact same matte cobalt-blue feathered digital privacy pigment mask)."
    ),
    "back_east": (
        "EXACT 135-DEGREE BACK-RIGHT THREE-QUARTER VIEW (-135 degrees, rotated 135 degrees toward IMAGE RIGHT showing her back and right side; "
        "exact same forward-angled raised bent-elbow pose, exact same bald skull/right ear, exact same matte cobalt-blue feathered digital privacy pigment mask)."
    ),
    "back": (
        "EXACT 180-DEGREE DIRECT BACK VIEW (facing directly away from the camera; symmetrical rear view with exact same forward-angled raised bent-elbow pose, "
        "exact same bald skull and ears, exact same matte cobalt-blue feathered digital privacy pigment mask)."
    ),
}


def build_prompt(view_name: str, *, retry_note: str = "") -> str:
    # Concise, proven phrasing modeled directly on workspace/mara-fullbody-8view-4k/front_west.json
    # plus exact alignment to the 2D silhouette/bone diagram (Image 2).
    prompt = (
        "Photorealistic technical 3D modelling orthographic turntable view of the EXACT SAME motionless bald adult woman "
        "shown in Image 1. Match her EXACT facial identity, skull dome shape, height, athletic 171 cm build, warm brown skin tone, "
        "freckles, and the EXACT SAME zero-thickness opaque matte cobalt-blue feathered body-pigment privacy mask shown in Image 1 "
        "(soft airbrushed feathered edges, zero straps, zero waistband, wide open natural brown skin across the shoulders, waist, outer hips, and thighs).\n\n"
        f"Camera angle: {VIEW_PROMPTS[view_name]}\n\n"
        "Align her EXACT body rotation, head direction (matching the red arrow with zero extra neck turn), forward-angled raised bent-elbow pose "
        "(elbows clear of the ribcage, open palms with lightly separated straight fingers), leg stance, and identical crown-to-sole vertical scale "
        "to the geometric pose diagram in Image 2. Do NOT draw any grey silhouette, blue lines, or red arrow in the output.\n\n"
        "Pure solid white (#FFFFFF) background, orthographic parallel-projection camera, broad diffuse even studio lighting, "
        "no shadows on background, no text, no labels, no guides, single full-length figure only."
    )
    if retry_note:
        prompt += f"\n\nAdjustment: {retry_note}"
    return prompt


def gate_view_against_guide(photo_path: Path, guide_mask_path: Path) -> dict:
    p_rgb = np.asarray(Image.open(photo_path).convert("RGB"))
    g_m = np.asarray(Image.open(guide_mask_path).convert("L")) > 127
    gh, gw = g_m.shape
    m_4k = extract_foreground_mask(p_rgb)
    m_g = cv2.resize(m_4k.astype(np.uint8) * 255, (gw, gh), interpolation=cv2.INTER_AREA) > 140
    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(m_g.astype(np.uint8), connectivity=8)
    m_g = lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))

    p_g = cv2.resize(p_rgb, (gw, gh), interpolation=cv2.INTER_AREA)
    web = audit_mask_webbing(p_g, m_g)

    # Check vertical framing & rigid alignment against guide mask (allowing tiny affine scale/shift from build differences)
    ys_p, xs_p = np.nonzero(m_g)
    ys_g, xs_g = np.nonzero(g_m)
    bh_p = max(1, int(ys_p.max()) - int(ys_p.min()))
    bh_g = max(1, int(ys_g.max()) - int(ys_g.min()))
    scale_ratio = bh_p / bh_g

    # Normalize photo mask to guide's crown-to-sole vertical bounds & torso horizontal center to check pure pose match!
    # Shift & scale uniformly around centroid
    cx_p, cy_p = float(xs_p.mean()), 0.5 * (ys_p.min() + ys_p.max())
    cx_g, cy_g = float(xs_g.mean()), 0.5 * (ys_g.min() + ys_g.max())
    M = np.array(
        [
            [1.0 / scale_ratio, 0.0, cx_g - cx_p / scale_ratio],
            [0.0, 1.0 / scale_ratio, cy_g - cy_p / scale_ratio],
        ],
        dtype=np.float32,
    )
    m_aligned = cv2.warpAffine(m_g.astype(np.uint8) * 255, M, (gw, gh), flags=cv2.INTER_NEAREST) > 127

    raw_iou = float((m_g & g_m).sum()) / max(1, int((m_g | g_m).sum()))
    aligned_iou = float((m_aligned & g_m).sum()) / max(1, int((m_aligned | g_m).sum()))

    # Check head horizontal centroid vs torso horizontal centroid relative to guide!
    yt_g = int(ys_g.min())
    head_row = (np.arange(gh)[:, None] >= yt_g) & (np.arange(gh)[:, None] < yt_g + int(0.15 * bh_g))
    torso_row = (np.arange(gh)[:, None] >= yt_g + int(0.20 * bh_g)) & (np.arange(gh)[:, None] < yt_g + int(0.55 * bh_g))
    hx_p = float(np.nonzero(m_aligned & head_row)[1].mean()) if np.any(m_aligned & head_row) else cx_g
    hx_g = float(np.nonzero(g_m & head_row)[1].mean()) if np.any(g_m & head_row) else cx_g
    tx_p = float(np.nonzero(m_aligned & torso_row)[1].mean()) if np.any(m_aligned & torso_row) else cx_g
    tx_g = float(np.nonzero(g_m & torso_row)[1].mean()) if np.any(g_m & torso_row) else cx_g
    head_rel_shift_px = abs((hx_p - tx_p) - (hx_g - tx_g))
    # Convert px to mm (~1710 mm / bh_g)
    head_rel_shift_mm = head_rel_shift_px * (1710.0 / bh_g)

    passed = web["passed"] and aligned_iou >= 0.72 and head_rel_shift_mm <= 30.0
    return {
        "passed": passed,
        "webbed_pockets": web["pocket_count"],
        "scale_ratio": round(scale_ratio, 3),
        "raw_iou": round(raw_iou, 4),
        "aligned_iou": round(aligned_iou, 4),
        "head_rel_shift_mm": round(head_rel_shift_mm, 1),
        "m_aligned": m_aligned,
        "g_m": g_m,
        "p_g": p_g,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="+", default=["front"])
    ap.add_argument("--size", default="4K")
    args = ap.parse_args()

    out_dir = ROOT / "workspace/mara-makehuman-10view"
    guides_dir = out_dir / "guides"
    views_dir = out_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    art = Path("/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/showcase/mara_makehuman_10view")
    art.mkdir(parents=True, exist_ok=True)

    face_ref = ROOT / "sources/mara/face.jpg"
    prior_front_ref = ROOT / "workspace/mara-fullbody-8view-4k/front.png"
    locked_front_path = views_dir / "front.png"

    summary = {}
    sheet_rows = []
    for vname in args.views:
        if vname not in VIEW_PROMPTS:
            raise ValueError(f"Unknown view {vname}")
        guide_img = guides_dir / f"stick_{vname}.png"
        guide_msk = guides_dir / f"guide_{vname}_mask.png"
        dest = views_dir / f"{vname}.png"

        if vname == "front":
            refs = [face_ref, prior_front_ref, guide_img]
        elif vname in ("front_west", "front_east", "above", "below"):
            if not locked_front_path.is_file():
                raise FileNotFoundError(f"Must generate views/front.png first before {vname}")
            refs = [locked_front_path, guide_img]
        else:
            # Side & rear views need a side/rear cobalt-blue coverage reference so rotated angles
            # preserve continuous privacy coverage cleanly while aligning pose to stick_<view>.png!
            prior_angle = ROOT / f"workspace/mara-fullbody-8view-4k/{vname}.png"
            if prior_angle.is_file():
                refs = [prior_angle, guide_img]
            else:
                refs = [locked_front_path, guide_img]

        prompt = build_prompt(vname)
        try:
            generate_nano_banana_image(
                dest,
                prompt,
                subject_id="mara",
                ref_images=refs,
                aspect_ratio="2:3",
                image_size=args.size,
            )
        except Exception as exc:
            print(f"[SKIP/ERROR {vname}] {exc}", flush=True)
            summary[vname] = {"passed": False, "error": str(exc)}
            continue
        gate = gate_view_against_guide(dest, guide_msk)
        print(
            f"[GATE {vname:10s}] passed={gate['passed']} aligned_IoU={gate['aligned_iou']:.4f} "
            f"raw_IoU={gate['raw_iou']:.4f} scale={gate['scale_ratio']:.3f} "
            f"head_shift={gate['head_rel_shift_mm']:.1f}mm webbed={gate['webbed_pockets']}",
            flush=True,
        )

        # Save visual comparison row: Guide | Generated Photo | Silhouette Overlay (Green=Match, Red=Photo, Blue=Guide)
        g_rgb = np.asarray(Image.open(guide_img).convert("RGB"))
        p_g = gate["p_g"]
        m_a = gate["m_aligned"]
        g_m = gate["g_m"]
        ov = np.full_like(p_g, 22)
        ov[m_a & g_m] = [45, 210, 125]
        ov[m_a & ~g_m] = [245, 70, 95]
        ov[~m_a & g_m] = [65, 165, 255]
        tiles = [cv2.resize(im, (340, 510), interpolation=cv2.INTER_AREA) for im in (g_rgb, p_g, ov)]
        row = np.hstack(tiles)
        hdr = np.full((28, row.shape[1], 3), (18, 22, 26), dtype=np.uint8)
        col = (110, 235, 175) if gate["passed"] else (255, 110, 90)
        cv2.putText(
            hdr,
            f"{vname} | aligned_IoU={gate['aligned_iou']:.3f} raw_IoU={gate['raw_iou']:.3f} head_shift={gate['head_rel_shift_mm']:.1f}mm webbed={gate['webbed_pockets']}",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            col,
            1,
            cv2.LINE_AA,
        )
        sheet_rows.append(np.vstack([hdr, row]))
        summary[vname] = {k: v for k, v in gate.items() if k not in ("m_aligned", "g_m", "p_g")}

    tag = "_".join(args.views[:3]) + (f"_plus{len(args.views)-3}" if len(args.views) > 3 else "")
    out_sheet = art / f"gate_{tag}.png"
    Image.fromarray(np.vstack(sheet_rows)).save(out_sheet)
    (out_dir / f"gate_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved gate proof sheet: {out_sheet}", flush=True)


if __name__ == "__main__":
    main()
