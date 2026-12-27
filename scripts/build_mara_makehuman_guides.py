"""Build Mara's exact 10-view MakeHuman forward-arm pose guides, masks, and metric macro depth maps.

Poses GNM Body v4 with Mara's fitted female build (`mara_gnm_fit.npz`) into a symmetric
MakeHuman-style scanning pose where:
  - Upper arms angle outward (~40 deg) and forward (~38 deg), elbows gently bent forward (~22 deg)
    so West (+90 deg) and East (-90 deg) profiles leave the entire ribcage, waist, armpit,
    bust profile, and back deltoids unobstructed.
  - Open palms face forward/inward with fingers cleanly splayed so zero finger gaps pinch.
  - 10 exact orthographic turntable cameras (front, front_west, front_east, above, below,
    west, east, back_west, back_east, back) share one common target and vertical framing (~88%).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thrum_pipeline.sculpt.lbs_torch import DifferentiableGNMBody
from thrum_pipeline.sculpt.people_locks import gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    compute_vertex_normals,
    rasterize_triangle_id_and_depth,
    unit_vectors,
)

VIEWS_10 = [
    ("front", 0.0, 0.0, "Direct Front (0°)"),
    ("front_west", 45.0, 0.0, "Front-Left Three-Quarter (+45°)"),
    ("front_east", -45.0, 0.0, "Front-Right Three-Quarter (-45°)"),
    ("above", 0.0, 28.0, "Front High-Angle Above (+28° pitch)"),
    ("below", 0.0, -22.0, "Front Low-Angle Below (-22° pitch)"),
    ("west", 90.0, 0.0, "Left Profile (+90°)"),
    ("east", -90.0, 0.0, "Right Profile (-90°)"),
    ("back_west", 135.0, 0.0, "Back-Left Three-Quarter (+135°)"),
    ("back_east", -135.0, 0.0, "Back-Right Three-Quarter (-135°)"),
    ("back", 180.0, 0.0, "Direct Back (180°)"),
]


def build_makehuman_pose_rotvecs(joint_names: tuple[str, ...]) -> torch.Tensor:
    """Symmetric MakeHuman forward-arm scanning pose with splayed fingers and neutral spine/head."""
    rv = np.zeros((len(joint_names), 3), dtype=np.float32)
    idx = {name: i for i, name in enumerate(joint_names)}

    def set_deg(name: str, rx: float, ry: float, rz: float) -> None:
        if name in idx:
            rv[idx[name]] = np.deg2rad([rx, ry, rz]).astype(np.float32)

    # Sweet-spot MakeHuman high-forward scanning pose:
    # - Upper arms raised +24 deg (to ~21 deg below horizontal) and angled +22 deg forward (+Z):
    #   clears lateral ribcage/waist/back in West/East profile WITHOUT pointing straight at Front camera!
    # - Elbows gently bent upward/forward so forearms angle cleanly outward-up inside |X| <= 56 cm,
    #   preventing BOTH Front hand foreshortening AND 3/4 hand-over-chest occlusion!
    # - Open palms facing forward with all 5 fingers widely splayed.
    # Forward-angled W-MakeHuman scanning pose:
    # Matches Mara's validated 4K Front silhouette (elbows out & bent upward, open forward palms,
    # 10 crisp separated fingers) WHILE pitching upper arms +32 deg FORWARD (+Z) so in West (+90)
    # and East (-90) profiles the elbows & forearms sit cleanly AHEAD of the ribcage & waist!
    set_deg("left_arm", 0.0, -32.0, -10.0)
    set_deg("right_arm", 0.0, 32.0, 10.0)

    # Bend elbows upward + outward so forearms & fingertips align cleanly with Mara's Front master
    set_deg("left_elbow", 8.0, -12.0, 80.0)
    set_deg("right_elbow", 8.0, 12.0, -80.0)

    # Narrow leg stance by 3 deg to match Mara's hip-width parallel legs
    set_deg("left_leg", 0.0, 0.0, -3.5)
    set_deg("right_leg", 0.0, 0.0, 3.5)

    # Open palms facing forward cleanly
    set_deg("left_hand", 8.0, 10.0, -4.0)
    set_deg("right_hand", 8.0, -10.0, 4.0)

    # Splay fingers widely apart so every inter-finger gap stays wide open
    set_deg("left_hand_thumb_1", -12.0, 16.0, -16.0)
    set_deg("right_hand_thumb_1", -12.0, -16.0, 16.0)
    set_deg("left_hand_index_1", 0.0, 12.0, 10.0)
    set_deg("right_hand_index_1", 0.0, -12.0, -10.0)
    set_deg("left_hand_middle_1", 0.0, 2.0, 2.0)
    set_deg("right_hand_middle_1", 0.0, -2.0, -2.0)
    set_deg("left_hand_ring_1", 0.0, -8.0, -6.0)
    set_deg("right_hand_ring_1", 0.0, 8.0, 6.0)
    set_deg("left_hand_pinky_1", 0.0, -18.0, -14.0)
    set_deg("right_hand_pinky_1", 0.0, 18.0, 14.0)

    return torch.from_numpy(rv)


def render_clean_clay_guide(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    vn_bl: np.ndarray,
    cam: CameraModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render neutral studio clay guide RGB (pure white bg), boolean mask, and metric depth (+Z toward cam)."""
    h, w = cam.height, cam.width
    tb, zb = rasterize_triangle_id_and_depth(verts_bl, faces, cam)
    hit = tb >= 0
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    depth_m = np.zeros((h, w), dtype=np.float32)

    ys, xs = np.nonzero(hit)
    tv = faces[tb[ys, xs]]
    nw = unit_vectors(vn_bl[tv[:, 0]] + vn_bl[tv[:, 1]] + vn_bl[tv[:, 2]])
    nc = unit_vectors(cam.world_normals_to_cam(nw)).astype(np.float32)

    # Broad even studio key + soft fill + rim so 3D form & pose orientation read unmistakably
    l1 = unit_vectors(np.array([[0.32, 0.38, 0.87]]))[0]
    l2 = unit_vectors(np.array([[-0.45, 0.20, 0.87]]))[0]
    diff = 0.56 * np.clip(nc @ l1, 0.0, 1.0) + 0.28 * np.clip(nc @ l2, 0.0, 1.0) + 0.24
    # Subtle fresnel contour edge for crisp silhouette readability
    lit = np.clip(diff, 0.14, 0.94)
    # Paint matching cobalt-blue modesty coverage directly on the 3D clay mannequin's chest & pelvis
    # so guides match Mara's exact 3D privacy-pigment placement across all 10 angles cleanly.
    v_hit = (verts_bl[tv[:, 0]] + verts_bl[tv[:, 1]] + verts_bl[tv[:, 2]]) / 3.0
    z_min, z_max = float(verts_bl[:, 2].min()), float(verts_bl[:, 2].max())
    zf = (v_hit[:, 2] - z_min) / max(1e-6, z_max - z_min)
    x_abs = np.abs(v_hit[:, 0])
    y_front = v_hit[:, 1]  # Blender -Y is front!
    is_bust_band = (zf >= 0.675) & (zf <= 0.755) & (x_abs <= 0.145) & (y_front < 0.02)
    is_pelvis_band = (zf >= 0.455) & (zf <= 0.545) & (x_abs <= 0.145)
    base_rgb = np.where(
        (is_bust_band | is_pelvis_band)[:, None],
        np.array([62.0, 96.0, 215.0])[None, :],
        np.array([202.0, 200.0, 198.0])[None, :],
    )
    col = np.clip(lit[:, None] * base_rgb, 0, 255).astype(np.uint8)
    rgb[ys, xs] = col
    # +Z toward camera relative to camera distance (so target plane = 0.0 m)
    cam_dist = float(np.linalg.norm(cam.cam_pos - (cam.cam_pos + cam.fwd * float(np.median(zb[hit])))))
    depth_m[ys, xs] = (cam_dist - zb[ys, xs]).astype(np.float32)
    return rgb, hit, depth_m


def main() -> None:
    out_dir = ROOT / "workspace/mara-makehuman-10view"
    guides_dir = out_dir / "guides"
    guides_dir.mkdir(parents=True, exist_ok=True)
    art = Path("/Users/RNEL/.gemini/antigravity/brain/b169bd81-0190-47d5-97a8-be4cb0bdf6e4/showcase/mara_makehuman_10view")
    art.mkdir(parents=True, exist_ok=True)

    body = DifferentiableGNMBody(device="cpu")
    fit_npz = np.load(ROOT / "workspace/m0d-gnm-prediction/mara_gnm_fit.npz")
    beta = torch.tensor(fit_npz["body_identity"], dtype=torch.float32)
    v_rest, j_rest = body.evaluate_neutral(beta)
    rotvecs = build_makehuman_pose_rotvecs(tuple(body.adapter.control_joint_names))
    v_posed_t = body.pose_lbs(v_rest, j_rest, rotvecs)
    v_yup = v_posed_t.detach().cpu().numpy().astype(np.float64)

    # Center vertically around Y=0, horizontally around X=0, Z centered on torso spine
    skin = body.skin_mask_np
    y_min, y_max = float(v_yup[skin, 1].min()), float(v_yup[skin, 1].max())
    body_h = y_max - y_min
    x_mid = 0.5 * (float(v_yup[skin, 0].min()) + float(v_yup[skin, 0].max()))
    z_torso = float(np.median(v_yup[skin & (np.abs(v_yup[:, 0]) < 0.15), 2]))
    v_yup -= np.array([x_mid, 0.5 * (y_min + y_max), z_torso], dtype=np.float64)

    # Keep only exterior skin triangles for clean mannequin guides (avoid floating eyeball/teeth clutter)
    faces = body.skin_triangles_np.astype(np.int32)
    v_bl = gnm_yup_to_blender_zup_np(v_yup)
    vn_bl = compute_vertex_normals(v_bl, faces)

    # Export posed MakeHuman mannequin GLB
    trimesh.Trimesh(vertices=v_yup.astype(np.float32), faces=faces, process=False).export(
        str(out_dir / "mannequin_makehuman.glb")
    )
    print(
        f"MakeHuman mannequin ready: height={body_h*100:.1f} cm, "
        f"X=[{v_yup[skin,0].min()*100:+.1f},{v_yup[skin,0].max()*100:+.1f}] cm, "
        f"Z=[{v_yup[skin,2].min()*100:+.1f},{v_yup[skin,2].max()*100:+.1f}] cm"
    )

    # Choose ortho_scale_m so body height fills ~84% of 2:3 vertical frame with generous white margin on all 4 sides
    world_h = body_h / 0.84
    ortho_scale_m = max(world_h * (2.0 / 3.0), float(np.max(np.abs(v_yup[skin, 0]))) * 2.0 / 0.84)
    gw, gh = 1024, 1536

    cameras_meta: dict[str, dict] = {}
    tiles_sheet = []
    west_zoom = None
    front_hands = None

    for vname, az, el, label in VIEWS_10:
        cam_d = {
            "camera_mode": "ortho",
            "mode": "ortho",
            "azimuth_deg": float(az),
            "elevation_deg": float(el),
            "distance_m": 4.0,
            "ortho_scale_m": round(float(ortho_scale_m), 5),
            "focal_mm": 85.0,
            "target_gltf_m": [0.0, 0.0, 0.0],
            "target_blender_m": [0.0, 0.0, 0.0],
            "width": 2218,
            "height": 3328,
        }
        cam = CameraModel.from_orbit_dict(cam_d, width=gw, height=gh)
        rgb, hit, depth_m = render_clean_clay_guide(v_bl, faces, vn_bl, cam)
        Image.fromarray(rgb).save(guides_dir / f"guide_{vname}.png")
        Image.fromarray((hit.astype(np.uint8) * 255)).save(guides_dir / f"guide_{vname}_mask.png")
        np.save(guides_dir / f"guide_{vname}_depth.npy", depth_m)
        cameras_meta[vname] = {"label": label, "camera": cam_d}

        # Add labeled thumbnail for 2x5 contact sheet
        th = cv2.resize(rgb, (320, 480), interpolation=cv2.INTER_AREA)
        cv2.rectangle(th, (0, 452), (320, 480), (18, 22, 26), -1)
        cv2.putText(th, f"{vname} ({az:+.0f}/{el:+.0f}deg)", (8, 472), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 235, 190), 1, cv2.LINE_AA)
        tiles_sheet.append(th)

        if vname == "west":
            # Zoom into torso/ribs/arm clearance in West Profile!
            west_zoom = rgb[240:980, 140:880].copy()
        if vname == "front":
            # Zoom into both hands in Front!
            ys, xs = np.nonzero(hit)
            front_hands = rgb[420:980, 20:1004].copy()

    (out_dir / "cameras.json").write_text(json.dumps(cameras_meta, indent=2) + "\n")
    row1 = np.hstack(tiles_sheet[:5])
    row2 = np.hstack(tiles_sheet[5:])
    sheet = np.vstack([row1, row2])
    Image.fromarray(sheet).save(art / "makehuman_10view_guides_sheet.png")
    if west_zoom is not None:
        Image.fromarray(west_zoom).save(art / "makehuman_west_profile_clearance.png")
    if front_hands is not None:
        Image.fromarray(front_hands).save(art / "makehuman_front_arms_hands.png")
    print("Saved 10 guides + contact sheet:", art / "makehuman_10view_guides_sheet.png")


if __name__ == "__main__":
    main()
