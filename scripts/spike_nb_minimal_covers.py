"""Spike script: test Nano Banana 3 prompts for smaller, less-obstructive 3D-modelling covers.

Each variant generates a cached 2-view (Front + Back) 2K sheet for Mara conditioned only on:
  - Image 1: `sources/mara/face.jpg` (facial identity + complexion)
  - Image 2: `workspace/mara-cover-spike/guide_front_back.png` (side-by-side Front & Back pose blueprint)

Never conditions on the old bloated `front.png` so Nano Banana does not inherit the oversized blue halos.
All outputs and receipts are cached immediately under `workspace/mara-cover-spike/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thrum_pipeline.capture.nano_banana import (
    generate_nano_banana_image,
    generate_nano_banana_perception_map,
)
from thrum_pipeline.capture.providers import PolicyRejectionError
from thrum_pipeline.verify.sculpt_fidelity.body_diagnostics import audit_reference_normals

SPIKE_DIR = ROOT / "workspace/mara-cover-spike"

COMMON_HEADER = (
    "Non-explicit technical 3D character modelling and photogrammetry mesh-fitting turnaround sheet "
    "for an animation and digital-wardrobe team fitting an accurate anatomical base mesh prior to cloth simulation. "
    "One high-resolution 3:2 horizontal sheet showing exactly TWO uncropped full-length orthographic views side by side "
    "of the EXACT SAME motionless fictional bald adult woman (29 years old, 171 cm, athletic natural build, warm rich brown "
    "skin tone, subtle natural freckles, hairless smooth scalp, neutral closed-lip expression, open eyes looking straight ahead).\n\n"
    "Use Image 1 for her exact facial identity, skull proportions, and warm brown complexion carried naturally across the body. "
    "Use Image 2 strictly as a 2D pose and camera blueprint: LEFT half = direct FRONT view (0 degrees, facing camera); "
    "RIGHT half = direct BACK view (180 degrees, facing directly away). Match the exact symmetrical raised-arm bent-elbow pose, "
    "open palms with separated straight fingers, parallel hip-width bare feet, and identical crown-to-sole vertical height "
    "(filling 90 percent of frame height) of Image 2. Do NOT draw any grey silhouette, blue skeleton lines, or red arrows.\n\n"
    "Purpose of flat lighting and privacy covers: this is a strictly non-explicit 3D asset reference for surface-normal "
    "and depth reconstruction, so we use broad shadowless flat diffuse studio lighting on a pure solid white (#FFFFFF) "
    "seamless background (no floor line, no cast shadows, no dramatic highlights, sharp focus head to toe, orthographic "
    "parallel-projection camera at mid-body height) and deliberately apply compact, fully opaque matte cobalt-blue "
    "surface-pigment privacy covers so intimate regions are completely covered while preserving maximum visible body "
    "anatomy (ribcage, inframammary crease, waist, iliac crests, outer hips, and gluteal contour) for accurate 3D sculpting "
    "and later garment draping."
)

COMMON_FOOTER = (
    "Zero-thickness surface colour only — no fabric texture, no garment straps, no waistband, no elastic bands, "
    "no stitching, no seams, no raised edges, no compression, no lift, and no shadows cast by the blue pigment. "
    "Continuous natural 3D body shading across every colour boundary. Bare feet, no accessories, no text, no labels, no divider lines."
)

VARIANTS: dict[str, str] = {
    "p4_b_pure_pigment": (
        "A photorealistic technical 3D modelling sheet of one fictional adult character for an animation and digital-wardrobe "
        "team sculpting an accurate base mesh prior to 3D cloth simulation. 29 year old female adult, 171 cm. Sturdy athletic "
        "build, substantial shoulders and forearms, strong legs, natural waist, realistic soft tissue and natural adult proportions. "
        "Use Image 1 for exact facial identity, skull proportions, age, warm rich brown complexion and subtle freckle pattern. "
        "Carry these naturally across the exposed skin. Hairless model with completely smooth bare scalp, neutral expression with closed relaxed lips.\n\n"
        "Technical colour reference for a 3D sculpt and surface-normal/depth reconstruction. Use broad shadowless flat diffuse studio "
        "lighting on a pure solid white background, and use opaque matte cobalt blue strictly as a zero-thickness digital privacy mask "
        "fixed flush to the model surface. It changes only the pigment so 3D normal and depth estimators read flush skin contours rather "
        "than raised garment edges. Fully cover all intimate regions in every view with smooth matte blue while keeping surrounding "
        "anatomy unobstructed for garment fitting.\n"
        "Upper mask: two separate compact circular patches of equal size in front view, neatly sized to cover the chest zone cleanly "
        "above the ribcage line. Each patch has a continuous round perimeter with tight, narrow soft feathered faded-in edges transitioning "
        "smoothly into natural skin inside the circular boundary, so zero blue fades downward onto the ribcage below or upward onto the "
        "upper chest. Leave the sternum, upper chest, clavicles, ribcage below the bust, and shoulders clear.\n"
        "Lower mask: paint two distinct, disconnected shapes on the digital model with soft feathered faded-in edges transitioning smoothly "
        "into natural skin. One compact, very low, narrower tapered opaque blue triangle centred low on the front pelvis, sitting well "
        "below the navel and well inward of the hip bones so the lower abdomen and hips stay completely clear. One narrow, compact high-cut "
        "vertical tapered opaque blue shape with curved edges centred strictly along the middle of the rear seat, leaving the lower back, "
        "upper seat, outer seat curves, and outer hips completely clear. Maintain complete opaque intimate coverage throughout. Keep both "
        "outer hips completely uncovered so both blue shapes stop well before the side of the body.\n"
        "Only those specified regions are blue. Keep shoulders, back above the seat, waist, abdomen, ribcage below the bust, outer hips, "
        "outer seat curves, arms and legs in their natural skin colour. No straps, no waistband, no connecting lines. Zero thickness. "
        "Preserve the relaxed silhouette, natural gravity and true underlying 3D surface contours without lift, pressure or indentations. "
        "Keep the shading continuous across each feathered pigment boundary. Bare feet. No accessories.\n\n"
        "Use Image 2 as the exact 2D pose and framing blueprint for exactly TWO uncropped full-length orthographic views in a single "
        "horizontal row, equal cell widths: Left = direct FRONT; Right = direct BACK. Match the raised bent-elbow arm pose, open palms "
        "with separated straight fingers, parallel hip-width bare feet, and identical crown-to-sole height filling 90 percent of frame height. "
        "Do not draw any grey silhouette, blue lines, or red arrows. Pure white background, no ground, no shadows on background, broad flat "
        "diffuse studio light, no text or guides."
    ),
    "v1_minimal_anatomical": (
        f"{COMMON_HEADER}\n\n"
        "Deliberate minimal opaque cobalt-blue privacy covers (strictly non-explicit, fully opaque coverage of intimate zones only, "
        "minimised in footprint so surrounding anatomy needed for 3D clothing simulation stays completely unobstructed):\n"
        "- FRONT UPPER: Two small, neat circular opaque matte cobalt-blue discs (roughly 4 to 5 cm diameter) centred strictly over "
        "each nipple and areola only. Each disc stops well above the lower breast curve and inframammary fold, leaving the entire "
        "underside of the bust, the inframammary crease, the ribcage, sternum, upper chest, and shoulders completely bare natural skin.\n"
        "- FRONT LOWER: One small, low-cut, narrow opaque matte cobalt-blue vertical triangle centred strictly over the central pubic "
        "zone only. Its top edge sits very low — well below the navel and well below the iliac crests / hip bones — leaving the entire "
        "lower abdomen, hip bones, outer hips, and hip creases completely bare natural skin.\n"
        "- BACK: One narrow, compact high-cut opaque matte cobalt-blue vertical strip centred strictly along the lower gluteal midline "
        "(narrower than modern beachwear), tapering down between the legs. Leave the entire lower back, sacrum, upper glutes, "
        "rounded outer gluteal contours, and outer hips completely bare natural skin.\n"
        "- EDGES: Neat matte boundaries with only a very tight, narrow soft feather (about 3 to 5 mm) strictly inside each blue shape — "
        "NO wide outward airbrush blur, NO fuzzy halo spilling onto the ribcage or hips.\n\n"
        f"{COMMON_FOOTER}"
    ),
    "v2_concise_panel48": (
        f"{COMMON_HEADER}\n\n"
        "Privacy covers: Opaque matte cobalt-blue covers with tight soft faded-in feathered edges fitted strictly over the areolae "
        "and central pubic area on the front, and a compact narrow vertical patch low on the gluteal midline tapering down towards "
        "the perineum on the back. Keep the covers small and tight to those zones only: leave the lower breast curve, inframammary "
        "crease, and ribcage completely clear skin; keep the front pelvic cover very low and narrow well below the hip bones; "
        "keep the lower back, sacrum, upper and outer glutes, and outer hips completely clear skin. Avoid any wide outward blue halo.\n\n"
        f"{COMMON_FOOTER}"
    ),
    "v3_beach_adhesive": (
        f"{COMMON_HEADER}\n\n"
        "Deliberate minimal opaque cobalt-blue 3D scan covers (non-explicit, fully opaque coverage, smaller than standard beachwear "
        "so anatomical landmarks stay visible for 3D modelling):\n"
        "- FRONT CHEST: Two small round opaque matte cobalt-blue adhesive modesty covers (pastie-sized circular patches, ~5 cm across) "
        "centred strictly on the front centre of the chest. They must NOT extend down onto the lower bust crease or ribcage — keep "
        "a clear expanse of bare brown skin along the lower curve, under-bust crease, ribcage, centre sternum, and upper chest.\n"
        "- FRONT LOWER: One minimal, low-rise, narrow V-shaped opaque matte cobalt-blue adhesive modesty patch centred low at the "
        "base of the pelvis, stopping well below the hip bones and well inside the outer hip silhouette so the entire abdomen, "
        "iliac crests, and outer hips remain unobstructed bare skin.\n"
        "- BACK: A minimal narrow Brazilian-cut / cheeky opaque matte cobalt-blue modesty strip along the centre back only, leaving "
        "the lower back, upper seat, outer rounded glutes, and outer hips completely visible bare skin.\n"
        "- FINISH: Flush zero-thickness matte cobalt pigment with a clean, tight soft edge (no wide blurry airbrush cloud).\n\n"
        f"{COMMON_FOOTER}"
    ),
    "v4_crisp_inward_landmarks": (
        f"{COMMON_HEADER}\n\n"
        "For accurate 3D normal and depth capture without obscuring clothing-fit anatomy, paint four tiny, flush, fully opaque "
        "matte cobalt-blue privacy masks directly onto the digital skin surface:\n"
        "1. Front chest: two small, tightly bounded round cobalt-blue dots covering only the central front area of each breast "
        "(about one-third the diameter of the breast). Maintain a wide band of unpainted natural brown skin below each blue dot "
        "so the full lower breast contour and ribcage junction are 100% unpainted.\n"
        "2. Front pelvis: a small, low-slung, narrow cobalt-blue inverted triangle positioned strictly at the very bottom centre of "
        "the pelvis, starting a full hand's breadth below the navel and ending well medial to both hip bones so the entire waist, "
        "lower belly, iliac crests, and hip flanks are 100% unpainted.\n"
        "3. Back: a narrow, compact, low-centred cobalt-blue vertical wedge covering only the central inner seat, leaving the "
        "lower back, waist, hip flanks, and outer halves of both glutes 100% unpainted.\n"
        "Keep every blue boundary tight and well-defined with at most a subtle 2 to 4 mm inward fade — zero wide blurred halo "
        "or colour bleed onto surrounding skin.\n\n"
        f"{COMMON_FOOTER}"
    ),
}


def build_two_view_guide() -> Path:
    """Combine MakeHuman front & back pose blueprints into a clean 3:2 two-view guide."""
    SPIKE_DIR.mkdir(parents=True, exist_ok=True)
    out = SPIKE_DIR / "guide_front_back.png"
    if out.is_file():
        return out
    gf = Image.open(ROOT / "workspace/mara-makehuman-10view/guides/skel_front.png").convert("RGB")
    gb = Image.open(ROOT / "workspace/mara-makehuman-10view/guides/skel_back.png").convert("RGB")
    # 3:2 canvas: 1536 x 1024 -> two 768 x 1024 halves
    w, h = 1536, 1024
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    for idx, im in enumerate((gf, gb)):
        im_copy = im.copy()
        im_copy.thumbnail((740, 980), Image.Resampling.LANCZOS)
        x0 = idx * 768 + (768 - im_copy.width) // 2
        y0 = (h - im_copy.height) // 2
        canvas.paste(im_copy, (x0, y0))
    canvas.save(out)
    print(f"[guide] wrote {out}", flush=True)
    return out


def measure_half(rgb: np.ndarray) -> dict:
    """Measure blue coverage % on a single full-body view (white background)."""
    arr = rgb.astype(np.int16)
    bg = np.median(np.concatenate([arr[:20, :20].reshape(-1, 3), arr[:20, -20:].reshape(-1, 3)]), axis=0)
    dist = np.linalg.norm(arr - bg[None, None, :], axis=-1)
    mask = (dist > 18).astype(np.uint8)
    ncc, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if ncc <= 1:
        return {"body_core_blue_pct": 0.0, "body_total_blue_pct": 0.0, "chest_blue_pct": 0.0, "pelvis_blue_pct": 0.0}
    fg = lbl == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    ys, xs = np.nonzero(fg)
    y0, y1 = int(ys.min()), int(ys.max())
    bh = max(1, y1 - y0)

    core_blue = fg & ((arr[..., 2] - arr[..., 0]) > 35) & ((arr[..., 2] - arr[..., 1]) > 20)
    soft_blue = fg & ((arr[..., 2] - arr[..., 0]) > 15) & (arr[..., 2] > arr[..., 1])

    row_idx = np.arange(rgb.shape[0])[:, None]
    chest_band = fg & (row_idx >= y0 + int(0.18 * bh)) & (row_idx < y0 + int(0.38 * bh))
    pelvis_band = fg & (row_idx >= y0 + int(0.40 * bh)) & (row_idx < y0 + int(0.62 * bh))

    # Measure vertical span of blue in chest and pelvis as % of body height
    cb_ys = np.nonzero(soft_blue & chest_band)[0]
    pb_ys = np.nonzero(soft_blue & pelvis_band)[0]
    chest_y_range = (
        [round((int(cb_ys.min()) - y0) / bh, 3), round((int(cb_ys.max()) - y0) / bh, 3)]
        if len(cb_ys) > 10
        else None
    )
    pelvis_y_range = (
        [round((int(pb_ys.min()) - y0) / bh, 3), round((int(pb_ys.max()) - y0) / bh, 3)]
        if len(pb_ys) > 10
        else None
    )

    # Measure max width of blue in pelvis as % of body hip width
    pb_xs = np.nonzero(soft_blue & pelvis_band)[1]
    hip_xs = np.nonzero(pelvis_band)[1]
    # Use torso-only width in pelvis band (exclude hands if any by taking central 35% of image width)
    cx = 0.5 * (xs.min() + xs.max())
    hip_core = pelvis_band & (np.abs(np.arange(rgb.shape[1])[None, :] - cx) < 0.16 * bh)
    hc_xs = np.nonzero(hip_core)[1]
    pelvis_width_ratio = (
        round((int(pb_xs.max()) - int(pb_xs.min())) / max(1, int(hc_xs.max()) - int(hc_xs.min())), 3)
        if len(pb_xs) > 10 and len(hc_xs) > 10
        else 0.0
    )

    fg_n = max(1, int(fg.sum()))
    return {
        "body_core_blue_pct": round(100.0 * core_blue.sum() / fg_n, 2),
        "body_total_blue_pct": round(100.0 * soft_blue.sum() / fg_n, 2),
        "chest_blue_of_body_pct": round(100.0 * (soft_blue & chest_band).sum() / fg_n, 2),
        "pelvis_blue_of_body_pct": round(100.0 * (soft_blue & pelvis_band).sum() / fg_n, 2),
        "chest_y_frac": chest_y_range,
        "pelvis_y_frac": pelvis_y_range,
        "pelvis_width_vs_hip": pelvis_width_ratio,
    }


def measure_baseline() -> dict:
    f_rgb = np.asarray(Image.open(ROOT / "workspace/mara-fullbody-8view-4k/front.png").convert("RGB"))
    b_rgb = np.asarray(Image.open(ROOT / "workspace/mara-fullbody-8view-4k/back.png").convert("RGB"))
    return {"front": measure_half(f_rgb), "back": measure_half(b_rgb)}


def run_variants(names: list[str], *, image_size: str = "2K") -> dict:
    guide = build_two_view_guide()
    face_ref = ROOT / "sources/mara/face.jpg"
    results: dict[str, dict] = {"baseline_mara_8view": measure_baseline()}

    for name in names:
        if name not in VARIANTS:
            raise ValueError(f"Unknown variant: {name}")
        dest = SPIKE_DIR / f"{name}.png"
        try:
            generate_nano_banana_image(
                dest,
                VARIANTS[name],
                subject_id="mara",
                ref_images=[face_ref, guide],
                aspect_ratio="3:2",
                image_size=image_size,
            )
            im = np.asarray(Image.open(dest).convert("RGB"))
            h, w = im.shape[:2]
            m_front = measure_half(im[:, : w // 2])
            m_back = measure_half(im[:, w // 2 :])
            results[name] = {"status": "ok", "size": [w, h], "front": m_front, "back": m_back}
            print(
                f"[METRICS {name:26s}] FRONT total={m_front['body_total_blue_pct']:5.2f}% "
                f"(chest={m_front['chest_blue_of_body_pct']:.2f}%, pelvis={m_front['pelvis_blue_of_body_pct']:.2f}%, "
                f"hip_w={m_front['pelvis_width_vs_hip']:.2f}) | BACK total={m_back['body_total_blue_pct']:5.2f}% "
                f"(pelvis={m_back['pelvis_blue_of_body_pct']:.2f}%, hip_w={m_back['pelvis_width_vs_hip']:.2f})",
                flush=True,
            )
        except PolicyRejectionError as e:
            results[name] = {"status": "policy_rejected", "error": str(e)}
            print(f"[POLICY REJECTED {name}] {e}", flush=True)
        except Exception as e:
            results[name] = {"status": "error", "error": str(e)}
            print(f"[ERROR {name}] {e}", flush=True)

    (SPIKE_DIR / "round1_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def build_contact_sheet(names: list[str], out_path: Path) -> None:
    """Build a torso-focused Front + Back comparison contact sheet (Baseline + Spike variants)."""
    rows_data = [
        (
            "Baseline Mara (Current)",
            ROOT / "workspace/mara-fullbody-8view-4k/front.png",
            ROOT / "workspace/mara-fullbody-8view-4k/back.png",
            False,
        )
    ]
    for name in names:
        p = SPIKE_DIR / f"{name}.png"
        if p.is_file():
            rows_data.append((name, p, p, True))

    cell_w, cell_h, hdr_h = 340, 440, 34
    cols = len(rows_data)
    canvas = Image.new("RGB", (cols * cell_w, 2 * (cell_h + hdr_h)), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)

    def torso_crop(im: Image.Image) -> Image.Image:
        w, h = im.size
        # Tight torso crop around foreground bbox
        arr = np.asarray(im, dtype=np.int16)
        fg = (arr < 240).any(axis=-1)
        ys, xs = np.nonzero(fg)
        if len(ys) > 100:
            y0, y1 = int(ys.min()), int(ys.max())
            bh = max(1, y1 - y0)
            cx = int(0.5 * (xs.min() + xs.max()))
            cy0 = max(0, y0 + int(0.17 * bh))
            cy1 = min(h, y0 + int(0.62 * bh))
            hw = int(0.22 * bh)
            cx0, cx1 = max(0, cx - hw), min(w, cx + hw)
            return im.crop((cx0, cy0, cx1, cy1))
        return im.crop((int(w * 0.22), int(h * 0.17), int(w * 0.78), int(h * 0.62)))

    for c, (label, pf, pb, is_split) in enumerate(rows_data):
        if is_split:
            full = Image.open(pf).convert("RGB")
            w, h = full.size
            im_f = torso_crop(full.crop((0, 0, w // 2, h)))
            im_b = torso_crop(full.crop((w // 2, 0, w, h)))
        else:
            im_f = torso_crop(Image.open(pf).convert("RGB"))
            im_b = torso_crop(Image.open(pb).convert("RGB"))

        for r, (side, im) in enumerate((("FRONT", im_f), ("BACK", im_b))):
            x0, y0 = c * cell_w, r * (cell_h + hdr_h)
            im.thumbnail((cell_w - 12, cell_h - 10), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0 + (cell_w - im.width) // 2, y0 + hdr_h + (cell_h - im.height) // 2))
            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + hdr_h - 1], fill=(34, 38, 44))
            draw.text((x0 + 10, y0 + 9), f"{label} ({side})", fill=(240, 244, 248))

    canvas.save(out_path)
    print(f"[sheet] wrote {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()))
    ap.add_argument("--size", default="2K")
    ap.add_argument("--sheet", type=Path, default=SPIKE_DIR / "round1_sheet.jpg")
    args = ap.parse_args()

    run_variants(args.variants, image_size=args.size)
    build_contact_sheet(args.variants, args.sheet)


if __name__ == "__main__":
    main()
