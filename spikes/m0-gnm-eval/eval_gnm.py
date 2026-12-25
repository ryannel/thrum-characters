"""Bounded head-to-head evaluation of Google GNM Body v4 (Apache 2.0) vs M0-B ICT+SOMA-X.

Audits:
1. Exact topology, parts, Euler characteristic, UVs, joints (64 control / 88 swing-twist),
   and skinning-weight max influences per vertex.
2. Body LBS deformation gates (overhead reach, forearm twist, hand curl, seated hip/knee)
   using thrum_pipeline.verify.evaluate_deformation_gate.
3. Facial/oral expression deformation gates AND lower-teeth rigidity check under open-mouth
   expressions (verifying whether linear mouth expressions distort teeth/enamel!).
4. Cycles clay contact sheets (neutral + body poses + close-up face/oral expressions)
   rendered in Blender for direct side-by-side visual comparison against ICT + SOMA-X.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".cache" / "gnm"))

from gnm.shape import gnm_numpy, gnm_udim, gnm_utils
from thrum_pipeline.contract import load_contract
from thrum_pipeline.controls.known_geometry import _build_lighting, camera_matrices_from_orbit
from thrum_pipeline.receipts import atomic_write_json, sha256_file
from thrum_pipeline.verify import evaluate_deformation_gate, principal_stretch

GNM_BODY_NPZ = ROOT / ".cache" / "gnm" / "models" / "gnm_body_v4.npz"
OUT_DIR = ROOT / "workspace" / "m0-gnm-eval"


def _euler_and_boundary(vertices: np.ndarray, quads: np.ndarray) -> dict[str, Any]:
    """Compute Euler characteristic, boundary edge count, and signed volume of a quad shell."""
    used = np.unique(quads)
    # Build undirected edges from quads
    e0 = quads[:, [0, 1]]
    e1 = quads[:, [1, 2]]
    e2 = quads[:, [2, 3]]
    e3 = quads[:, [3, 0]]
    all_e = np.vstack([e0, e1, e2, e3])
    sorted_e = np.sort(all_e, axis=1)
    uniq_e, counts = np.unique(sorted_e, axis=0, return_counts=True)
    boundary = int(np.sum(counts == 1))
    nonmanifold = int(np.sum(counts > 2))
    euler = int(len(used) - len(uniq_e) + len(quads))

    # Signed volume via triangulated quads
    t1 = quads[:, [0, 1, 2]]
    t2 = quads[:, [0, 2, 3]]
    tris = np.vstack([t1, t2])
    v0, v1, v2 = vertices[tris[:, 0]], vertices[tris[:, 1]], vertices[tris[:, 2]]
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    return {
        "used_vertices": int(len(used)),
        "quads": int(len(quads)),
        "edges": int(len(uniq_e)),
        "boundary_edges": boundary,
        "nonmanifold_edges": nonmanifold,
        "euler_characteristic": euler,
        "signed_volume_m3": round(vol, 6),
    }


def _rigid_procrustes_error_mm(rest: np.ndarray, posed: np.ndarray) -> float:
    """Max residual vertex error (mm) after best-fit proper rigid transform (det=+1)."""
    c0 = rest.mean(axis=0)
    c1 = posed.mean(axis=0)
    x0 = rest - c0
    x1 = posed - c1
    H = x0.T @ x1
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    fitted = x0 @ R.T + c1
    return float(np.linalg.norm(posed - fitted, axis=1).max() * 1000.0)


def _render_mesh_views(
    bpy: Any,
    verts_gltf_m: np.ndarray,
    tris: np.ndarray,
    skin_tri_mask: np.ndarray,
    views: list[tuple[str, np.ndarray, float, float, float, float]],
    out_dir: Path,
    prefix: str,
    samples: int = 16,
    res: tuple[int, int] = (384, 384),
) -> list[tuple[str, Path]]:
    """Render neutral clay views of a GNM pose in Blender Cycles (converting +Y up -> +Z up)."""
    from mathutils import Matrix

    contract = load_contract()
    b2g = np.asarray(contract["coordinates"]["blender_to_gltf_matrix_3x3"], dtype=float)
    g2b = b2g.T  # glTF (+Y up, +Z fwd) -> Blender (+Z up, -Y fwd)
    verts_bl = verts_gltf_m @ g2b.T
    # Shift feet to Z=0 in Blender
    z_min = float(verts_bl[:, 2].min())
    verts_bl = verts_bl.copy()
    verts_bl[:, 2] -= z_min

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.preferences.addon_enable(module="cycles")
    scene = bpy.context.scene

    mesh = bpy.data.meshes.new("GNMMesh")
    mesh.from_pydata(verts_bl.tolist(), [], tris.tolist())
    mesh.update()
    obj = bpy.data.objects.new("GNM", mesh)
    scene.collection.objects.link(obj)
    for p in mesh.polygons:
        p.use_smooth = True

    clay_skin = bpy.data.materials.new("ClaySkin")
    clay_skin.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.58, 0.55, 0.52, 1.0)
    clay_skin.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.62
    clay_inner = bpy.data.materials.new("ClayInner")
    clay_inner.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.28, 0.27, 0.29, 1.0)
    clay_inner.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.40
    obj.data.materials.append(clay_skin)
    obj.data.materials.append(clay_inner)
    for idx, poly in enumerate(mesh.polygons):
        poly.material_index = 0 if skin_tri_mask[idx] else 1

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 0
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 4
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "AgX"

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.sensor_width = 36.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.02
    cam_data.clip_end = 30.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    rendered: list[tuple[str, Path]] = []
    for label, target_gl, az, el, dist, focal in views:
        target_bl = np.asarray(target_gl, dtype=float) @ g2b.T
        target_bl[2] -= z_min
        cam_data.lens = focal
        info = camera_matrices_from_orbit(
            target=target_bl,
            azimuth_deg=az,
            elevation_deg=el,
            distance_m=dist,
            focal_mm=focal,
            sensor_width_mm=36.0,
            width=res[0],
            height=res[1],
            blender_to_gltf_3x3=b2g,
        )
        cam_obj.matrix_world = Matrix(info["cam_to_world_blender_4x4"])
        lights = _build_lighting(bpy, scene, target_bl, "neutral_soft")
        bpy.context.view_layer.update()

        tmp = out_dir / "renders" / f"_{prefix}_{label}.rgba.png"
        dst = out_dir / "renders" / f"{prefix}_{label}.png"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(tmp)
        bpy.ops.render.render(write_still=True)

        with Image.open(tmp) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        a = rgba[:, :, 3:4].astype(np.float32) / 255.0
        bg = np.array([34, 39, 46], dtype=np.float32)[None, None, :]
        comp = np.clip(rgba[:, :, :3].astype(np.float32) * a + bg * (1.0 - a), 0, 255).astype(np.uint8)
        Image.fromarray(comp, mode="RGB").save(dst)
        tmp.unlink(missing_ok=True)
        for lo in lights:
            bpy.data.objects.remove(lo, do_unlink=True)
        rendered.append((label, dst))
    return rendered


def _make_sheet(items: list[tuple[str, Path]], out_path: Path, title: str, cols: int = 4) -> None:
    tw, th = 340, 340
    header_h, label_h = 34, 24
    rows = max(1, math.ceil(len(items) / cols))
    board = Image.new("RGB", (cols * tw, header_h + rows * (th + label_h)), (22, 26, 32))
    draw = ImageDraw.Draw(board)
    draw.text((12, 8), title, fill=(240, 224, 196))
    for i, (label, path) in enumerate(items):
        r, c = divmod(i, cols)
        x0, y0 = c * tw, header_h + r * (th + label_h)
        with Image.open(path) as im:
            im_rgb = im.convert("RGB")
            im_rgb.thumbnail((tw - 8, th - 8), Image.Resampling.LANCZOS)
            board.paste(im_rgb, (x0 + (tw - im_rgb.width) // 2, y0 + label_h + (th - im_rgb.height) // 2))
        draw.text((x0 + 8, y0 + 4), label, fill=(224, 232, 240))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, format="JPEG", quality=93)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gnm = gnm_numpy.GNM.from_custom_file(str(GNM_BODY_NPZ))
    v_rest = np.asarray(gnm(), dtype=np.float64)
    quads = np.asarray(gnm.quads, dtype=np.int32)
    tris = np.asarray(gnm.triangles, dtype=np.int32)
    q_tiles = np.asarray(gnm_udim.quad_tiles(gnm), dtype=np.int32)
    t_tiles = np.asarray(gnm_udim.triangle_tiles(gnm), dtype=np.int32)

    skin_quads = quads[q_tiles == int(gnm_udim.UdimTile.SKIN)]
    skin_tris = tris[t_tiles == int(gnm_udim.UdimTile.SKIN)]
    skin_mask = t_tiles == int(gnm_udim.UdimTile.SKIN)

    # 1. Structural & skinning weight audit
    sw = np.asarray(gnm.deformation_rig.skinning_weights, dtype=np.float64)  # (D, V)
    nnz_per_v = (sw > 1e-6).sum(axis=0)
    over_4 = int(np.sum(nnz_per_v > 4))

    parts_summary = {}
    for tile in gnm_udim.UdimTile:
        q_cnt = int(np.sum(q_tiles == int(tile)))
        t_cnt = int(np.sum(t_tiles == int(tile)))
        if q_cnt > 0:
            uvs = np.asarray(gnm.quad_uvs[q_tiles == int(tile)], dtype=np.float64)
            parts_summary[tile.name] = {
                "udim": int(tile),
                "quads": q_cnt,
                "triangles": t_cnt,
                "uv_min": uvs.reshape(-1, 2).min(0).round(4).tolist(),
                "uv_max": uvs.reshape(-1, 2).max(0).round(4).tolist(),
            }

    skin_shell = _euler_and_boundary(v_rest, skin_quads)

    # 2. Body pose stress tests (using native 88-joint swing-twist LBS, NO pose correctives)
    jnames = list(gnm.joint_names)
    def jidx(name: str) -> int:
        return jnames.index(name)

    def eval_pose(rot_dict: dict[str, tuple[float, float, float]]) -> np.ndarray:
        # World-aligned rotations -> bone-aligned rotations via GNM's built-in converter!
        rot_world = np.zeros((gnm.num_joints, 3), dtype=np.float32)
        for k, val in rot_dict.items():
            rot_world[jidx(k)] = np.asarray(val, dtype=np.float32)
        rot_ba = gnm.world_aligned_to_bone_aligned_rotations(rot_world)
        return np.asarray(gnm(rotations=rot_ba), dtype=np.float64)

    # Note: GNM is +Y up, +Z forward, +X is subject's left (let's verify from joint coords!).
    j_rest = np.asarray(gnm.template_joint_positions, dtype=np.float64)
    left_arm_x = float(j_rest[jidx("left_arm"), 0])
    sign_l = 1.0 if left_arm_x > 0 else -1.0

    # Overhead reach: raise left arm ~140 deg + clavicle 25 deg
    v_reach = eval_pose({
        "left_shoulder": (0.0, 0.0, sign_l * math.radians(24.0)),
        "left_arm": (0.0, 0.0, sign_l * math.radians(135.0)),
        "right_shoulder": (0.0, 0.0, -sign_l * math.radians(24.0)),
        "right_arm": (0.0, 0.0, -sign_l * math.radians(135.0)),
    })
    # Forearm twist + finger curl
    v_twist = eval_pose({
        "left_arm": (math.radians(35.0), 0.0, -sign_l * math.radians(30.0)),
        "left_elbow": (math.radians(-70.0), 0.0, 0.0),
        "left_hand": (0.0, sign_l * math.radians(65.0), 0.0),
        **{
            f"left_hand_{f}_{k}": (0.0, 0.0, -sign_l * math.radians(35.0))
            for f in ("index", "middle", "ring", "pinky")
            for k in (2, 3, 4)
        },
    })
    # Seated 95 deg hip + 95 deg knee flexion
    v_sit = eval_pose({
        "left_leg": (math.radians(-92.0), 0.0, 0.0),
        "right_leg": (math.radians(-92.0), 0.0, 0.0),
        "left_knee": (math.radians(92.0), 0.0, 0.0),
        "right_knee": (math.radians(92.0), 0.0, 0.0),
    })

    # Measure raw 88-joint swing-twist stretch on outer skin
    pose_metrics = {}
    for pname, vp in [("reach_159deg", v_reach), ("twist_curl", v_twist), ("sit_92deg", v_sit)]:
        s = principal_stretch(v_rest, vp, skin_tris)
        vol_info = _euler_and_boundary(vp, skin_quads)
        vol_change_pct = 100.0 * (vol_info["signed_volume_m3"] - skin_shell["signed_volume_m3"]) / skin_shell["signed_volume_m3"]
        pose_metrics[pname] = {
            "max_stretch": round(float(s[:, 1].max()), 4),
            "p999_stretch": round(float(np.percentile(s[:, 1], 99.9)), 4),
            "min_stretch": round(float(s[:, 0].min()), 4),
            "min_area_ratio": round(float(s[:, 2].min()), 4),
            "volume_change_pct": round(vol_change_pct, 3),
        }

    # 3. Facial expression & lower-teeth rigidity test!
    exp_map = gnm_utils.region_to_component_indices_map(gnm_utils.BasisType.EXPRESSION, gnm)
    lower_teeth_mask = np.asarray(gnm.vertex_group_mask("lower_teeth_and_gums"), dtype=bool)
    upper_teeth_mask = np.asarray(gnm.vertex_group_mask("upper_teeth_and_gums"), dtype=bool)
    head_mask = np.asarray(gnm.vertex_group_mask("head"), dtype=bool)
    face_skin_tris = skin_tris[head_mask[skin_tris].all(axis=1)]

    # Probe first 6 lower_face_region PCA modes (at +2.5 sigma and -2.5 sigma) to find jaw-open / smile / OO
    lf_idx = exp_map["lower_face_region"]
    eye_l_idx = exp_map["left_eye_region"]
    eye_r_idx = exp_map["right_eye_region"]
    tongue_idx = exp_map["tongue"]

    # Find which lower_face mode opens the mouth most (largest downward drop of lower teeth center)
    best_open = (0.0, lf_idx[0], 1.0)
    lt_y0 = float(v_rest[lower_teeth_mask, 1].mean())
    for idx in lf_idx[:15]:
        for sgn in (1.0, -1.0):
            e = np.zeros(gnm.expression_dim, dtype=np.float32)
            e[idx] = 2.5 * sgn
            v_e = np.asarray(gnm(expression=e), dtype=np.float64)
            drop_mm = (lt_y0 - float(v_e[lower_teeth_mask, 1].mean())) * 1000.0
            if drop_mm > best_open[0]:
                best_open = (drop_mm, idx, sgn)

    # Build 3 representative expression poses: Open AA (max jaw drop), Asymmetric Smile-ish (mode 1/2), Blink + Tongue
    e_open = np.zeros(gnm.expression_dim, dtype=np.float32)
    e_open[best_open[1]] = 2.5 * best_open[2]
    v_open = np.asarray(gnm(expression=e_open), dtype=np.float64)

    e_smile = np.zeros(gnm.expression_dim, dtype=np.float32)
    e_smile[lf_idx[1]] = 2.2
    v_smile = np.asarray(gnm(expression=e_smile), dtype=np.float64)

    e_tongue = e_open.copy()
    e_tongue[tongue_idx[0]] = 1.0
    e_tongue[tongue_idx[1]] = 2.5
    v_tongue = np.asarray(gnm(expression=e_tongue), dtype=np.float64)

    e_blink = np.zeros(gnm.expression_dim, dtype=np.float32)
    e_blink[eye_l_idx[0]] = 2.5
    e_blink[eye_r_idx[0]] = 2.5
    v_blink = np.asarray(gnm(expression=e_blink), dtype=np.float64)

    face_metrics = {}
    for fname, vf in [("open_mouth", v_open), ("expr_mode1", v_smile), ("open_tongue", v_tongue), ("eye_mode0", v_blink)]:
        gate = evaluate_deformation_gate(v_rest, vf, face_skin_tris, region="face", stage=fname)
        lt_rigid_err = _rigid_procrustes_error_mm(v_rest[lower_teeth_mask], vf[lower_teeth_mask])
        ut_rigid_err = _rigid_procrustes_error_mm(v_rest[upper_teeth_mask], vf[upper_teeth_mask])
        lt_drop_mm = (lt_y0 - float(vf[lower_teeth_mask, 1].mean())) * 1000.0
        face_metrics[fname] = {
            "passed_facial_gate": gate.passed,
            "max_stretch": round(gate.max_stretch, 4),
            "min_stretch": round(gate.min_stretch, 4),
            "min_area_ratio": round(gate.min_area_ratio, 4),
            "min_normal_dot": round(gate.min_normal_dot, 4),
            "inverted_triangles": gate.inverted_triangles,
            "lower_teeth_drop_mm": round(lt_drop_mm, 2),
            "lower_teeth_nonrigid_err_mm": round(lt_rigid_err, 4),
            "upper_teeth_nonrigid_err_mm": round(ut_rigid_err, 4),
        }

    # 4. Render Cycles clay contact sheets (Body poses + Face/Oral expressions)
    import bpy

    height_m = float(v_rest[:, 1].max() - v_rest[:, 1].min())
    body_mid = np.array([0.0, 0.50 * height_m, 0.0])
    head_mid = v_rest[head_mask].mean(axis=0)
    head_mid[1] += 0.01
    shoulder_l = j_rest[jidx("left_arm")].copy()
    hand_l = j_rest[jidx("left_hand")].copy()
    hip_mid = j_rest[jidx("hips")].copy()

    body_tiles: list[tuple[str, Path]] = []
    body_tiles += _render_mesh_views(
        bpy, v_rest, tris, skin_mask,
        [
            ("neutral_front", body_mid, 0.0, 0.0, 3.2, 85.0),
            ("neutral_left45", body_mid, 45.0, 0.0, 3.2, 85.0),
            ("neutral_rear", body_mid, 180.0, 0.0, 3.2, 85.0),
            ("neutral_hand", hand_l, 0.0, 25.0, 0.55, 85.0),
        ],
        OUT_DIR, "body_neutral",
    )
    body_tiles += _render_mesh_views(
        bpy, v_reach, tris, skin_mask,
        [
            ("reach_front", shoulder_l * [0.5, 1.0, 1.0], 0.0, 5.0, 1.15, 85.0),
            ("reach_rear", shoulder_l * [0.5, 1.0, 1.0], 180.0, 5.0, 1.15, 85.0),
        ],
        OUT_DIR, "body_reach",
    )
    body_tiles += _render_mesh_views(
        bpy, v_twist, tris, skin_mask,
        [("twist_hand", v_twist[gnm.vertex_group_mask("left_hand")].mean(0), 25.0, 15.0, 0.65, 85.0)],
        OUT_DIR, "body_twist",
    )
    body_tiles += _render_mesh_views(
        bpy, v_sit, tris, skin_mask,
        [("sit_hip_side", hip_mid + [0.0, -0.08, 0.15], 90.0, 0.0, 1.55, 85.0)],
        OUT_DIR, "body_sit",
    )
    _make_sheet(
        body_tiles,
        OUT_DIR / "gnm_body_poses.jpg",
        "Google GNM Body v4 (Apache 2.0, 88-joint raw LBS) - Neutral, Overhead Reach, Twist/Hand, Seated Hip",
        cols=4,
    )

    face_tiles: list[tuple[str, Path]] = []
    for tag, vf in [("neutral", v_rest), ("open_AA", v_open), ("open_tongue", v_tongue), ("eye_expr", v_blink)]:
        face_tiles += _render_mesh_views(
            bpy, vf, tris, skin_mask,
            [
                (f"{tag}_front", head_mid, 0.0, 0.0, 0.72, 105.0),
                (f"{tag}_oblique", head_mid, 38.0, 0.0, 0.72, 105.0),
            ],
            OUT_DIR, f"face_{tag}",
        )
    _make_sheet(
        face_tiles,
        OUT_DIR / "gnm_face_expressions.jpg",
        "Google GNM Body v4 (Apache 2.0) - Face & Oral Expressions (Neutral, Open AA, Tongue, Eye)",
        cols=4,
    )

    report = {
        "model": "google/gnm-v4/v4_0/gnm_body.npz",
        "license": "Apache-2.0",
        "sha256": sha256_file(GNM_BODY_NPZ),
        "num_vertices": int(gnm.num_vertices),
        "num_quads": int(len(quads)),
        "num_triangles": int(len(tris)),
        "height_m": round(height_m, 4),
        "identity_dim": int(gnm.identity_dim),
        "expression_dim": int(gnm.expression_dim),
        "control_joints": int(gnm.num_joints),
        "deform_joints": int(sw.shape[0]),
        "skinning_max_influences": int(nnz_per_v.max()),
        "vertices_over_4_weights": over_4,
        "has_jaw_bone": any("jaw" in j.lower() for j in jnames),
        "has_tongue_bones": any("tongue" in j.lower() for j in jnames),
        "skin_shell": skin_shell,
        "parts": parts_summary,
        "body_raw_88joint_lbs_metrics": pose_metrics,
        "face_expression_metrics": face_metrics,
        "sheets": {
            "body": str(OUT_DIR / "gnm_body_poses.jpg"),
            "face": str(OUT_DIR / "gnm_face_expressions.jpg"),
        },
    }
    atomic_write_json(OUT_DIR / "gnm_eval_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
