"""Render labeled multi-angle & zoomed visual-inspection sheets for Mara's 10-view sculpt.

Produces three clearly labeled contact sheets (every column labeled on every row):
  1. `overview_10view_clay_and_normals.png` — all 10 views: Ref Photo | Ref Normal | Sculpt Normal | Sculpt Clay
  2. `zooms_anatomical_regions.png`         — zoomed crops of Face, Hands, Elbows/Armpits, Above Crown,
                                              Below Under-Chin/Bust, Profile Ribcage, Back Deltoids/Spine
  3. `unfamiliar_obliques_clay.png`         — 6 held-out oblique angles (Clay + Normal) to catch inter-view seams
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thrum_pipeline.sculpt.people_locks import gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    compute_vertex_normals,
    rasterize_triangle_id_and_depth,
    unit_vectors,
)

PUB_DIR = ROOT / "web/public/sculpt-inspector/mara_makehuman_10view"
ART_DIR = Path(
    "/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/showcase/mara_makehuman_10view"
)


def _font(size: int = 16):
    for p in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_clay_and_normal(
    v_bl: np.ndarray,
    f_all: np.ndarray,
    vn_bl: np.ndarray,
    cam_dict: dict,
    width: int,
    height: int,
    *,
    normal_sign: tuple[float, float] = (-1.0, 1.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize studio-lit clay RGB, camera-space normal RGB, and hit mask."""
    cam = CameraModel.from_orbit_dict(cam_dict, width=width, height=height)
    tb, _ = rasterize_triangle_id_and_depth(v_bl, f_all, cam)
    hit = tb >= 0

    clay = np.full((height, width, 3), 26, dtype=np.uint8)
    nrgb = np.zeros((height, width, 3), dtype=np.uint8)
    if not np.any(hit):
        return clay, nrgb, hit

    hy, hx = np.nonzero(hit)
    tv = f_all[tb[hy, hx]]
    nw = unit_vectors(vn_bl[tv[:, 0]] + vn_bl[tv[:, 1]] + vn_bl[tv[:, 2]])
    nc = unit_vectors(cam.world_normals_to_cam(nw))

    # Match reference normal map sign convention (Lotus: -X, +Y, +Z)
    sx, sy = normal_sign
    vis = np.stack([nc[:, 0] * sx, nc[:, 1] * sy, nc[:, 2]], axis=-1)
    n_u8 = np.clip((vis * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nrgb[hy, hx] = n_u8

    # Three-point studio clay shading in camera space (key upper-right, soft cool fill left, rim)
    key = np.array([0.45, 0.58, 0.68], dtype=np.float64)
    key /= np.linalg.norm(key)
    fill = np.array([-0.62, 0.25, 0.74], dtype=np.float64)
    fill /= np.linalg.norm(fill)
    rim = np.array([0.0, 0.50, -0.86], dtype=np.float64)
    rim /= np.linalg.norm(rim)

    nd_k = np.maximum(0.0, nc @ key)
    nd_f = np.maximum(0.0, nc @ fill)
    nd_r = np.maximum(0.0, 1.0 - np.abs(nc[:, 2])) ** 2.2 * np.maximum(0.15, nc @ rim + 0.35)
    # Subtle warm sculptural clay tone
    base = np.array([194.0, 189.0, 183.0], dtype=np.float64)
    lit = (
        base * (0.14 + 0.76 * nd_k[:, None])
        + np.array([150.0, 170.0, 198.0]) * (0.22 * nd_f[:, None])
        + np.array([225.0, 232.0, 245.0]) * (0.28 * nd_r[:, None])
    )
    clay[hy, hx] = np.clip(lit, 0, 255).astype(np.uint8)
    return clay, nrgb, hit


def label_tile(img: np.ndarray, text: str, *, bar_h: int = 24) -> np.ndarray:
    H, W = img.shape[:2]
    canvas = np.full((H + bar_h, W, 3), 18, dtype=np.uint8)
    canvas[bar_h:] = img
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    draw.text((8, 4), text, fill=(238, 242, 248), font=_font(14))
    return np.asarray(pil)


def crop_box(img: np.ndarray, x0: float, y0: float, x1: float, y1: float, out_wh: tuple[int, int]) -> np.ndarray:
    H, W = img.shape[:2]
    ix0 = max(0, min(W - 2, int(round(x0 * W))))
    ix1 = max(ix0 + 1, min(W, int(round(x1 * W))))
    iy0 = max(0, min(H - 2, int(round(y0 * H))))
    iy1 = max(iy0 + 1, min(H, int(round(y1 * H))))
    sub = img[iy0:iy1, ix0:ix1]
    return cv2.resize(sub, out_wh, interpolation=cv2.INTER_AREA)


def main() -> None:
    manifest = json.loads((PUB_DIR / "manifest.json").read_text())
    glb_path = PUB_DIR / manifest["sculpt_glb"]
    scene = trimesh.load(str(glb_path), force="mesh")
    v_bl = gnm_yup_to_blender_zup_np(np.asarray(scene.vertices, dtype=np.float64))
    f_all = np.asarray(scene.faces, dtype=np.int32)
    vn_bl = compute_vertex_normals(v_bl, f_all)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Full 10-view overview (2 meta-columns x 5 rows, each view shows 4 labeled tiles)
    render_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    rw, rh = 554, 832
    tile_w, tile_h = 260, 390
    view_rows = []
    for v in manifest["views"]:
        vn = v["view_name"]
        ph = np.asarray(Image.open(PUB_DIR / v["channels"]["photo"]).convert("RGB"))
        nr = np.asarray(Image.open(PUB_DIR / v["channels"]["normal"]).convert("RGB"))
        ph_r = cv2.resize(ph, (rw, rh), interpolation=cv2.INTER_AREA)
        nr_r = cv2.resize(nr, (rw, rh), interpolation=cv2.INTER_AREA)
        clay, s_nrm, _ = render_clay_and_normal(v_bl, f_all, vn_bl, v["camera"], rw, rh)
        render_cache[vn] = (ph_r, nr_r, s_nrm, clay)

        row_tiles = [
            label_tile(cv2.resize(ph_r, (tile_w, tile_h), interpolation=cv2.INTER_AREA), f"{vn} | Ref Photo"),
            label_tile(cv2.resize(nr_r, (tile_w, tile_h), interpolation=cv2.INTER_AREA), f"{vn} | Ref Normal"),
            label_tile(cv2.resize(s_nrm, (tile_w, tile_h), interpolation=cv2.INTER_AREA), f"{vn} | Sculpt Normal"),
            label_tile(cv2.resize(clay, (tile_w, tile_h), interpolation=cv2.INTER_AREA), f"{vn} | Sculpt Clay"),
        ]
        view_rows.append(np.concatenate(row_tiles, axis=1))

    # Stack as 2 halves side-by-side (5 views left, 5 views right) with divider
    left_col = np.concatenate(view_rows[:5], axis=0)
    right_col = np.concatenate(view_rows[5:], axis=0)
    div = np.full((left_col.shape[0], 10, 3), 42, dtype=np.uint8)
    overview = np.concatenate([left_col, div, right_col], axis=1)
    ov_path = ART_DIR / "overview_10view_clay_and_normals.png"
    Image.fromarray(overview).save(ov_path)
    print(f"Wrote {ov_path} ({overview.shape[1]}x{overview.shape[0]})")

    # 2) High-res zoomed anatomical crops (render at 1109x1664 for crisp zoomed inspection!)
    zw, zh = 1109, 1664
    zoom_specs = [
        ("front", "Front Face", (0.37, 0.04, 0.63, 0.21)),
        ("front", "Front Left Hand", (0.76, 0.16, 0.99, 0.36)),
        ("front", "Front Right Hand", (0.01, 0.16, 0.24, 0.36)),
        ("front", "Front Bust/Armpits/Elbows", (0.18, 0.20, 0.82, 0.45)),
        ("above", "Above (+28) Crown & Shoulders", (0.20, 0.04, 0.80, 0.36)),
        ("below", "Below (-22) Under-Chin & Bust", (0.22, 0.14, 0.78, 0.46)),
        ("west", "West (+90) Head & Ribcage", (0.22, 0.05, 0.78, 0.52)),
        ("east", "East (-90) Head & Ribcage", (0.22, 0.05, 0.78, 0.52)),
        ("back", "Back (180) Deltoids/Arms/Spine", (0.14, 0.14, 0.86, 0.54)),
    ]
    hi_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    view_by_name = {v["view_name"]: v for v in manifest["views"]}
    z_rows = []
    crop_wh = (320, 320)
    for vn, title, box in zoom_specs:
        if vn not in hi_cache:
            v = view_by_name[vn]
            ph = cv2.resize(np.asarray(Image.open(PUB_DIR / v["channels"]["photo"]).convert("RGB")), (zw, zh), interpolation=cv2.INTER_AREA)
            nr = cv2.resize(np.asarray(Image.open(PUB_DIR / v["channels"]["normal"]).convert("RGB")), (zw, zh), interpolation=cv2.INTER_AREA)
            cl, sn, _ = render_clay_and_normal(v_bl, f_all, vn_bl, v["camera"], zw, zh)
            hi_cache[vn] = (ph, nr, sn, cl)
        ph, nr, sn, cl = hi_cache[vn]
        x0, y0, x1, y1 = box
        z_rows.append(
            np.concatenate(
                [
                    label_tile(crop_box(ph, x0, y0, x1, y1, crop_wh), f"{title} | Ref Photo"),
                    label_tile(crop_box(nr, x0, y0, x1, y1, crop_wh), f"{title} | Ref Normal"),
                    label_tile(crop_box(sn, x0, y0, x1, y1, crop_wh), f"{title} | Sculpt Normal"),
                    label_tile(crop_box(cl, x0, y0, x1, y1, crop_wh), f"{title} | Sculpt Clay"),
                ],
                axis=1,
            )
        )
    zoom_sheet = np.concatenate(z_rows, axis=0)
    zm_path = ART_DIR / "zooms_anatomical_regions.png"
    Image.fromarray(zoom_sheet).save(zm_path)
    print(f"Wrote {zm_path} ({zoom_sheet.shape[1]}x{zoom_sheet.shape[0]})")

    # 3) Unfamiliar oblique angles (NOT in training views!) to catch inter-view seams / cracks / slivers
    base_cam = dict(view_by_name["front"]["camera"])
    unfamiliar = [
        ("Oblique +22° / +12°", 22.0, 12.0),
        ("Oblique -22° / -10°", -22.0, -10.0),
        ("Oblique +68° / +14°", 68.0, 14.0),
        ("Oblique -68° / +14°", -68.0, 14.0),
        ("Oblique +156° / +10°", 156.0, 10.0),
        ("Oblique -156° / -10°", -156.0, -10.0),
    ]
    ob_rows = []
    for i in range(0, len(unfamiliar), 2):
        pair_tiles = []
        for lbl, az, el in unfamiliar[i : i + 2]:
            cd = dict(base_cam)
            cd["azimuth_deg"] = az
            cd["elevation_deg"] = el
            cl, sn, _ = render_clay_and_normal(v_bl, f_all, vn_bl, cd, 480, 720)
            pair_tiles.append(label_tile(cv2.resize(cl, (340, 510)), f"{lbl} | Sculpt Clay"))
            pair_tiles.append(label_tile(cv2.resize(sn, (340, 510)), f"{lbl} | Sculpt Normal"))
        ob_rows.append(np.concatenate(pair_tiles, axis=1))
    ob_sheet = np.concatenate(ob_rows, axis=0)
    ob_path = ART_DIR / "unfamiliar_obliques_clay.png"
    Image.fromarray(ob_sheet).save(ob_path)
    print(f"Wrote {ob_path} ({ob_sheet.shape[1]}x{ob_sheet.shape[0]})")


if __name__ == "__main__":
    main()
