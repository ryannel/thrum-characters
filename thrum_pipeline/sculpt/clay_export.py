"""Pure clay GLB exporter and multi-angle + close-up (Ear / Hand / Foot) inspection renderer.

Exports zero-texture matte neutral clay GLBs so sculpt geometry is judged honestly without
hiding behind albedo textures, hair, or clothing. Supports both `standard` (37k quads)
and `hero` (1x Catmull-Clark ~148k quads) detail tiers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..controls.known_geometry import _build_lighting, camera_matrices_from_orbit
from ..gnm.body_adapter import GNMBodyAdapter
from .lbs_torch import DifferentiableGNMBody
from .ray_lock_solver import SculptResult


def export_sculpt_clay_glb(
    sculpt_result: SculptResult,
    out_glb: Path,
    *,
    apply_pose_rotvecs_64: np.ndarray | None = None,
    apply_root_translation: np.ndarray | None = None,
    subdivide_levels: int = 0,
) -> Path:
    """Export the sculpted GNM Body v4 mesh as a clean, matte clay GLB."""
    import bpy
    import torch

    ad = GNMBodyAdapter()
    if apply_pose_rotvecs_64 is not None:
        db = DifferentiableGNMBody(ad)
        v_t = torch.tensor(sculpt_result.neutral_sculpted_vertices, dtype=torch.float32)
        j_t = torch.tensor(sculpt_result.neutral_joints_64, dtype=torch.float32)
        rv_t = torch.tensor(apply_pose_rotvecs_64, dtype=torch.float32)
        rt_t = torch.tensor(apply_root_translation, dtype=torch.float32) if apply_root_translation is not None else None
        verts_yup = db.pose_lbs(v_t, j_t, rv_t, root_translation=rt_t).numpy().astype(np.float64)
    else:
        verts_yup = sculpt_result.neutral_sculpted_vertices.copy()

    # Convert Y-up (X, Y, Z) -> Blender Z-up (X, -Z, Y)
    verts_bl = np.column_stack([verts_yup[:, 0], -verts_yup[:, 2], verts_yup[:, 1]])
    parts = ad.split_parts(vertices_override=verts_yup)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    clay_mat = bpy.data.materials.new("NeutralSculptClay")
    clay_mat.use_nodes = True
    bsdf = clay_mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.64, 0.61, 0.58, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.48

    for pname in ("Body", "EyeLeft", "EyeRight", "UpperTeethGums", "LowerTeethGums", "Tongue"):
        p = parts[pname]
        pv_bl = np.column_stack([p.vertices[:, 0], -p.vertices[:, 2], p.vertices[:, 1]])
        mesh = bpy.data.meshes.new(pname)
        mesh.from_pydata(pv_bl.tolist(), [], p.quads.tolist())
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
        obj = bpy.data.objects.new(pname, mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.data.materials.append(clay_mat)
        if subdivide_levels > 0 and pname == "Body":
            mod = obj.modifiers.new("HeroSubsurf", type="SUBSURF")
            mod.levels = int(subdivide_levels)
            mod.render_levels = int(subdivide_levels)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.modifier_apply(modifier=mod.name)

    out = Path(out_glb).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        export_yup=True,
        export_normals=True,
    )
    return out


def render_clay_inspection_sheet(
    clay_glb: Path,
    out_png: Path,
    *,
    title: str,
    compare_glb: Path | None = None,
    compare_label: str = "Ground Truth",
    samples: int = 20,
) -> Path:
    """Render pure clay inspection sheet: Full Body (Front/45/90/Rear) + Close-ups (Head/Ear/Hand/Foot)."""
    import bpy
    from mathutils import Matrix

    def _render_panels(glb_path: Path, prefix: str, tmp_dir: Path) -> list[tuple[str, Image.Image]]:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = int(samples)
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.view_settings.view_transform = "AgX"

        bpy.ops.import_scene.gltf(filepath=str(glb_path))
        clay_mat = bpy.data.materials.new("_ClayInspect")
        clay_mat.use_nodes = True
        bsdf = clay_mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.62, 0.59, 0.56, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.45

        pts = []
        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            if "cornea" in obj.name.lower():
                obj.hide_render = True
                continue
            obj.data.materials.clear()
            obj.data.materials.append(clay_mat)
            mw = obj.matrix_world
            for v in obj.data.vertices:
                pts.append(list(mw @ v.co))
        arr = np.asarray(pts, dtype=np.float64)
        bmin, bmax = arr.min(axis=0), arr.max(axis=0)
        h = float(bmax[2] - bmin[2])
        cx = float(0.5 * (bmin[0] + bmax[0]))
        cy = float(0.5 * (bmin[1] + bmax[1]))

        # Locate anatomical close-up targets from bounding proportions
        body_mid = np.array([cx, cy, bmin[2] + 0.50 * h])
        head_mid = np.array([cx, cy, bmax[2] - 0.125])
        # Left hand sits near max +X around 0.50-0.62 H; feet sit near bmin[2] + 0.045
        hand_pts = arr[(arr[:, 0] > bmax[0] - 0.16) & (arr[:, 2] < bmin[2] + 0.72 * h) & (arr[:, 2] > bmin[2] + 0.38 * h)]
        hand_mid = hand_pts.mean(axis=0) if len(hand_pts) > 20 else np.array([bmax[0] - 0.07, cy, bmin[2] + 0.55 * h])
        foot_pts = arr[arr[:, 2] < bmin[2] + 0.10]
        foot_mid = foot_pts.mean(axis=0) if len(foot_pts) > 20 else np.array([cx, cy, bmin[2] + 0.05])

        shots = [
            ("Full Front", body_mid, 0.0, 0.0, max(2.9, h * 1.95), 85.0, 320, 440),
            ("Full 45°", body_mid, 45.0, 0.0, max(2.9, h * 1.95), 85.0, 320, 440),
            ("Full Profile", body_mid, 90.0, 0.0, max(2.9, h * 1.95), 85.0, 320, 440),
            ("Full Rear", body_mid, 180.0, 0.0, max(2.9, h * 1.95), 85.0, 320, 440),
            ("Head Front", head_mid, 0.0, 0.0, 0.72, 105.0, 340, 440),
            ("Head + Ear Profile", head_mid, -90.0, 0.0, 0.70, 105.0, 340, 440),
            ("Hand Close-Up", hand_mid, 18.0, 10.0, 0.56, 105.0, 340, 440),
            ("Feet Close-Up", foot_mid, 38.0, 18.0, 0.76, 105.0, 340, 440),
        ]

        cam_data = bpy.data.cameras.new("InspectCam")
        cam_obj = bpy.data.objects.new("InspectCam", cam_data)
        scene.collection.objects.link(cam_obj)
        scene.camera = cam_obj

        # Set soft grey studio world
        world = bpy.data.worlds.new("ClayWorld")
        scene.world = world
        world.use_nodes = True
        bg = world.node_tree.nodes.get("Background")
        bg.inputs["Color"].default_value = (0.14, 0.15, 0.17, 1.0)
        bg.inputs["Strength"].default_value = 0.4

        out_imgs: list[tuple[str, Image.Image]] = []
        for s_idx, (label, tgt, az, el, dist, fl, rw, rh) in enumerate(shots):
            for o in list(scene.objects):
                if o.type == "LIGHT":
                    bpy.data.objects.remove(o, do_unlink=True)
            _build_lighting(bpy, scene, tgt, "raking_left" if "Profile" in label or "Close-Up" in label else "neutral_soft")
            ci = camera_matrices_from_orbit(
                target=tgt,
                azimuth_deg=az,
                elevation_deg=el,
                distance_m=dist,
                focal_mm=fl,
                sensor_width_mm=36.0,
                width=rw,
                height=rh,
                blender_to_gltf_3x3=np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float),
            )
            cam_obj.data.lens = fl
            cam_obj.data.sensor_width = 36.0
            cam_obj.data.sensor_fit = "HORIZONTAL"
            cam_obj.matrix_world = Matrix(ci["cam_to_world_blender_4x4"])
            scene.render.resolution_x = rw
            scene.render.resolution_y = rh
            scene.render.film_transparent = False
            p = tmp_dir / f"{prefix}_{s_idx}.png"
            scene.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            im = Image.open(p).convert("RGB")
            draw = ImageDraw.Draw(im)
            draw.rectangle([0, 0, rw, 22], fill=(20, 22, 26))
            draw.text((8, 5), f"{prefix}: {label}", fill=(240, 240, 240))
            out_imgs.append((label, im))
        return out_imgs

    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f"_clay_tmp_{out.stem}"
    tmp.mkdir(exist_ok=True)

    rows: list[list[tuple[str, Image.Image]]] = [_render_panels(Path(clay_glb), title, tmp)]
    if compare_glb is not None and Path(compare_glb).is_file():
        rows.append(_render_panels(Path(compare_glb), compare_label, tmp))

    # Arrange 8 shots as 2 rows x 4 columns per model (or 4 rows when comparing side-by-side)
    grid_rows: list[list[Image.Image]] = []
    for r in rows:
        grid_rows.append([im for _, im in r[:4]])
        grid_rows.append([im for _, im in r[4:8]])

    cell_w = max(im.width for gr in grid_rows for im in gr)
    cell_h = max(im.height for gr in grid_rows for im in gr)
    sheet = Image.new("RGB", (cell_w * 4, cell_h * len(grid_rows)), (24, 26, 30))
    for ri, gr in enumerate(grid_rows):
        for ci, im in enumerate(gr):
            sheet.paste(im, (ci * cell_w, ri * cell_h))
    sheet.save(out)
    return out
