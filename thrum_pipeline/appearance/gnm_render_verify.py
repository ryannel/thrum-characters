"""Offline Blender Cycles verification renderer for GNM Body v4 Stage 2 + Stage 5 outputs.

Builds a clean temporary Cycles scene from a fitted GNM Body identity + Stage 5
appearance texture suite (`skin_albedo`, `skin_normal`, `skin_roughness`, `eye_albedo`,
`eye_roughness`, `teeth_gums_albedo`, `tongue_albedo`) and renders a labeled 4-lighting
close-up contact sheet (`midday_sun`, `overcast`, `raking`, `dim_warm`) comparing
clay vs calibrated delit skin & dual-shell optical eyes (including clearcoat cornea IOR 1.376).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..controls.known_geometry import LIGHTING_PRESETS, _build_lighting, camera_matrices_from_orbit
from ..gnm.body_adapter import GNMBodyAdapter, GNMPartMesh
from ..receipts import atomic_write_json


def _yup_to_blender_zup(pts: np.ndarray) -> np.ndarray:
    """Convert GNM Y-up (X right, Y up, Z front) -> Blender Z-up (X right, -Z front, Y up)."""
    p = np.asarray(pts, dtype=np.float64)
    return np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])


def _create_blender_mesh(name: str, part: GNMPartMesh, collection) -> Any:
    import bpy

    verts_bl = _yup_to_blender_zup(part.vertices)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts_bl.tolist(), [], part.quads.tolist())
    uv_layer = mesh.uv_layers.new(name="UVMap")
    # Assign per-loop UVs directly from quad_uvs (Q, 4, 2)
    uv_flat = part.quad_uvs.reshape(-1, 2)
    for loop_idx, uv in enumerate(uv_flat):
        uv_layer.data[loop_idx].uv = (float(uv[0]), float(uv[1]))
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def _make_clay_material(name: str = "GNM_Clay"):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.56, 0.54, 0.52, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.52
    return mat


def _load_image_node(nt, path: Path, colorspace: str, loc: tuple[int, int]):
    import bpy

    img = bpy.data.images.load(str(Path(path).resolve()), check_existing=True)
    img.colorspace_settings.name = colorspace
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = img
    node.location = loc
    return node


def _make_skin_material(tex_dir: Path):
    import bpy

    mat = bpy.data.materials.new("GNM_Skin")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    tex_col = _load_image_node(nt, tex_dir / "skin_albedo.png", "sRGB", (-600, 300))
    tex_rgh = _load_image_node(nt, tex_dir / "skin_roughness.png", "Non-Color", (-600, 0))
    tex_nrm = _load_image_node(nt, tex_dir / "skin_normal.png", "Non-Color", (-600, -300))

    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.location = (-260, -300)
    nrm_node.inputs["Strength"].default_value = 0.28

    nt.links.new(tex_col.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(tex_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    # Calibrated physical Random Walk SSS (3.0 mm scale, warm dermal radius) — non-waxy!
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.45
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.0030
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.18)
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.40
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.38
    return mat


def _make_eye_interior_material(tex_dir: Path):
    import bpy

    mat = bpy.data.materials.new("GNM_EyeInterior")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex_col = _load_image_node(nt, tex_dir / "eye_albedo.png", "sRGB", (-500, 200))
    tex_rgh = _load_image_node(nt, tex_dir / "eye_roughness.png", "Non-Color", (-500, -100))
    nt.links.new(tex_col.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.85
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.03
    if "Coat IOR" in bsdf.inputs:
        bsdf.inputs["Coat IOR"].default_value = 1.376
    return mat


def _make_cornea_material():
    import bpy

    mat = bpy.data.materials.new("GNM_Cornea")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.015
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.376
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.98
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = 0.14
    return mat


def _make_oral_material(name: str, albedo_path: Path, rough_path: Path):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = _load_image_node(nt, albedo_path, "sRGB", (-500, 150))
    tr = _load_image_node(nt, rough_path, "Non-Color", (-500, -150))
    nt.links.new(tc.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.35
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.12
    return mat


def render_gnm_appearance_sheet(
    character_id: str,
    *,
    body_identity: np.ndarray,
    tex_dir: Path,
    out_dir: Path,
    res: int = 512,
    samples: int = 32,
    neutral_vertices_override: np.ndarray | None = None,
) -> Path:
    """Render a 2-row (clay vs textured) x 4-lighting moving-light close-up sheet in Cycles."""
    import bpy
    from mathutils import Matrix

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tex_dir = Path(tex_dir)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"

    ad = GNMBodyAdapter()
    parts = ad.split_parts(identity=body_identity, vertices_override=neutral_vertices_override)
    objs = {name: _create_blender_mesh(name, part, scene.collection) for name, part in parts.items()}

    # Compute exact face center in Blender Z-up from hockey_mask.
    verts_all = (
        np.asarray(neutral_vertices_override, dtype=np.float64)
        if neutral_vertices_override is not None
        else ad.evaluate_neutral(body_identity)[0]
    )
    hm_bl = _yup_to_blender_zup(verts_all[ad.vertex_groups["hockey_mask"] > 0.5])
    face_center = hm_bl.mean(axis=0)
    # Aim slightly below eye midpoint to frame head, eyes, lips, and seamless neck-to-clavicle.
    target = np.array([face_center[0], face_center[1], face_center[2] - 0.025], dtype=np.float64)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 85.0
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    mat_clay = _make_clay_material()
    mat_skin = _make_skin_material(tex_dir)
    mat_eye = _make_eye_interior_material(tex_dir)
    mat_cornea = _make_cornea_material()
    mat_teeth = _make_oral_material("GNM_TeethGums", tex_dir / "teeth_gums_albedo.png", tex_dir / "teeth_gums_roughness.png")
    mat_tongue = _make_oral_material("GNM_Tongue", tex_dir / "tongue_albedo.png", tex_dir / "tongue_roughness.png")

    textured_map = {
        "Body": mat_skin,
        "EyeLeft": mat_eye,
        "EyeRight": mat_eye,
        "CorneaLeft": mat_cornea,
        "CorneaRight": mat_cornea,
        "UpperTeethGums": mat_teeth,
        "LowerTeethGums": mat_teeth,
        "Tongue": mat_tongue,
    }

    # 4 views/lighting presets: neutral 3/4 + midday_sun front + raking_left 3/4 + overcast close-up.
    shots = [
        ("neutral_soft", 0.0, 2.0, 0.85, "front_neutral"),
        ("overhead_sun", -28.0, 3.0, 0.85, "3q_midday"),
        ("raking_left", 24.0, 2.0, 0.80, "3q_raking"),
        ("raking_right", 0.0, 0.0, 0.62, "closeup_eyes_lips"),
    ]

    tiles_clay: list[tuple[str, Image.Image]] = []
    tiles_tex: list[tuple[str, Image.Image]] = []

    for mode, collector in (("clay", tiles_clay), ("textured", tiles_tex)):
        for name, obj in objs.items():
            obj.data.materials.clear()
            if mode == "clay":
                # Hide outer cornea shell in clay mode so eyeball curvature reads cleanly.
                obj.hide_render = name.startswith("Cornea")
                obj.data.materials.append(mat_clay)
            else:
                obj.hide_render = False
                obj.data.materials.append(textured_map[name])

        for preset, az_deg, el_deg, dist, label in shots:
            # Remove previous lights before building the next lighting preset.
            for o in list(scene.objects):
                if o.type == "LIGHT":
                    bpy.data.objects.remove(o, do_unlink=True)
            _build_lighting(bpy, scene, target, preset)
            cam_info = camera_matrices_from_orbit(
                target=target,
                azimuth_deg=az_deg,
                elevation_deg=el_deg,
                distance_m=dist,
                focal_mm=85.0,
                sensor_width_mm=36.0,
                width=res,
                height=res,
                blender_to_gltf_3x3=np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float),
            )
            cam_obj.matrix_world = Matrix(cam_info["cam_to_world_blender_4x4"])
            fpath = out / f"{mode}_{label}.png"
            scene.render.filepath = str(fpath)
            bpy.ops.render.render(write_still=True)
            collector.append((f"{mode}: {label}", Image.open(fpath).convert("RGB")))

    # Assemble 2 x 4 contact sheet
    sheet = Image.new("RGB", (res * 4, res * 2), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for row_idx, row_tiles in enumerate((tiles_clay, tiles_tex)):
        for col_idx, (lbl, im) in enumerate(row_tiles):
            x0 = col_idx * res
            y0 = row_idx * res
            sheet.paste(im, (x0, y0))
            draw.rectangle([x0 + 6, y0 + 6, x0 + 220, y0 + 30], fill=(12, 12, 16))
            draw.text((x0 + 12, y0 + 11), f"{character_id} | {lbl}", fill=(240, 240, 240))

    sheet_path = out / f"{character_id}_gnm_appearance_sheet.png"
    sheet.save(sheet_path)
    atomic_write_json(
        out / f"{character_id}_gnm_appearance_verify.json",
        {
            "character_id": character_id,
            "sheet": str(sheet_path),
            "resolution_per_tile": res,
            "samples": samples,
        },
    )
    return sheet_path
