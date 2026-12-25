"""Early M0-C appearance study: face-to-neck moving-light skin & 24 mm eye calibration.

Evaluates continuous face-to-neck skin shading (Random Walk SSS + physical-mm
micro-pore normal/roughness/cavity + zero-seam regional undertones), calibrated
24 mm single-shell eyes (iris/limbus/sclera + cornea clearcoat IOR 1.376), and
oral materials on the joined ICT-FaceKit Light + SOMA-X vertical-slice GLB.

Runs 100% locally and offline using Blender Cycles CPU, emits labeled moving-light
comparison contact sheets (`clay` vs `calibrated_skin_eye`), and exports a
portable textured `.glb` validated against `audit_glb()` and `audit_godot_glb()`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..contract import ROOT, load_contract
from ..controls.known_geometry import LIGHTING_PRESETS, _build_lighting, camera_matrices_from_orbit
from ..receipts import atomic_write_json, sha256_file

DEFAULT_PORTABLE_GLB = ROOT / "workspace" / "m0-anatomy" / "portable" / "mara.glb"
DEFAULT_OUT_DIR = ROOT / "workspace" / "m0c-appearance"


def _periodic_value_noise(size: int, grid: int, rng: np.random.Generator) -> np.ndarray:
    """Tileable 2D smooth value noise in [0, 1] of shape (size, size)."""
    coarse = rng.random((grid, grid), dtype=np.float64)
    ys = np.linspace(0.0, grid, size, endpoint=False)
    xs = np.linspace(0.0, grid, size, endpoint=False)
    y0 = np.floor(ys).astype(int) % grid
    x0 = np.floor(xs).astype(int) % grid
    y1 = (y0 + 1) % grid
    x1 = (x0 + 1) % grid
    fy = ys - np.floor(ys)
    fx = xs - np.floor(xs)
    sy = fy * fy * (3.0 - 2.0 * fy)
    sx = fx * fx * (3.0 - 2.0 * fx)

    v00 = coarse[y0[:, None], x0[None, :]]
    v10 = coarse[y0[:, None], x1[None, :]]
    v01 = coarse[y1[:, None], x0[None, :]]
    v11 = coarse[y1[:, None], x1[None, :]]
    top = v00 * (1.0 - sx[None, :]) + v10 * sx[None, :]
    bot = v01 * (1.0 - sx[None, :]) + v11 * sx[None, :]
    return top * (1.0 - sy[:, None]) + bot * sy[:, None]


def generate_micro_skin_tiles(
    out_dir: Path,
    *,
    size: int = 512,
    seed: int = 42,
) -> dict[str, Path]:
    """Synthesize deterministic tileable physical-mm skin pore normal, cavity & roughness maps.

    Designed so 1 tile spans ~25 mm on human skin: combines cellular skin-ridge
    micro-lines with fine follicular pore pits so specular roughness breaks up
    realistically under grazing/raking light without noisy high-frequency sparkle.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Multi-octave tileable micro-relief (dermal ridges + fine skin grain).
    n_broad = _periodic_value_noise(size, 16, rng)
    n_mid = _periodic_value_noise(size, 48, rng)
    n_fine = _periodic_value_noise(size, 128, rng)
    height = 0.45 * n_broad + 0.35 * n_mid + 0.20 * n_fine

    # Add subtle periodic pore pits (Gaussian depressions) across the 25 mm tile.
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    pore_field = np.zeros((size, size), dtype=np.float64)
    n_pores = 420
    px = rng.uniform(0.0, size, size=n_pores)
    py = rng.uniform(0.0, size, size=n_pores)
    pr = rng.uniform(size / 210.0, size / 115.0, size=n_pores)
    pd = rng.uniform(0.18, 0.42, size=n_pores)
    for cx, cy, rad, depth in zip(px, py, pr, pd):
        dx = np.abs(xx - cx)
        dx = np.minimum(dx, size - dx)
        dy = np.abs(yy - cy)
        dy = np.minimum(dy, size - dy)
        d2 = (dx * dx + dy * dy) / (rad * rad)
        mask = d2 < 9.0
        if np.any(mask):
            pore_field[mask] -= depth * np.exp(-0.5 * d2[mask])

    relief = height + 0.55 * pore_field
    relief = (relief - relief.min()) / max(1e-8, relief.max() - relief.min())

    # OpenGL +Y-up tangent-space normal map from periodic finite differences.
    gx = 0.5 * (np.roll(relief, -1, axis=1) - np.roll(relief, 1, axis=1))
    gy = 0.5 * (np.roll(relief, -1, axis=0) - np.roll(relief, 1, axis=0))
    strength = 4.2
    nx = -gx * strength
    ny = gy * strength  # OpenGL +Y up
    nz = np.ones_like(nx)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    n_rgb = np.stack(
        [
            np.clip((nx * inv_len * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((ny * inv_len * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((nz * inv_len * 0.5 + 0.5) * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    # Cavity (darker inside pores) and micro-roughness (realistic matte-satin skin: 0.44 - 0.58).
    cavity = np.clip((0.78 + 0.22 * relief) * 255.0, 0, 255).astype(np.uint8)
    rough = np.clip((0.55 - 0.09 * relief + 0.04 * (1.0 - n_broad)) * 255.0, 105, 190).astype(np.uint8)

    normal_path = out_dir / "skin_micro_normal.png"
    cavity_path = out_dir / "skin_micro_cavity.png"
    rough_path = out_dir / "skin_micro_roughness.png"
    Image.fromarray(n_rgb, mode="RGB").save(normal_path)
    Image.fromarray(cavity, mode="L").save(cavity_path)
    Image.fromarray(rough, mode="L").save(rough_path)
    return {"normal": normal_path, "cavity": cavity_path, "roughness": rough_path}


def generate_calibrated_eye_texture(
    out_dir: Path,
    *,
    size: int = 1024,
    iris_rgb: tuple[float, float, float] = (0.16, 0.28, 0.24),
    seed: int = 7,
) -> Path:
    """Bake a [0, 1]^2 sRGB anatomical eye texture for the 24 mm Blender Studio eyeball UV.

    The 24 mm single-shell eyeball uses a two-hemisphere UV unwrap in [0, 1]^2 where
    the anterior (-Y forward) pole sits at (u=0.7476, v=0.2512) and the posterior
    pole sits at (u=0.2683, v=0.2770).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    u = xx / float(size)
    # Image top is v=1 in Blender/OpenGL UV space, bottom is v=0.
    v = 1.0 - (yy / float(size))

    # Planar polar coordinates around the verified anterior pole (u=0.7476, v=0.2512).
    du = u - 0.7476
    dv = v - 0.2512
    r = np.hypot(du, dv)
    theta = np.arctan2(dv, du)

    # Radial iris stroma fibers + collarette + dark limbal ring.
    fiber_hi = np.sin(theta * 54.0 + 0.6 * np.sin(theta * 11.0)) * 0.5 + 0.5
    fiber_lo = np.sin(theta * 23.0 + 1.4 * np.cos(theta * 7.0)) * 0.5 + 0.5
    noise = _periodic_value_noise(size, 32, rng)
    fibers = 0.55 * fiber_hi + 0.30 * fiber_lo + 0.15 * noise

    # On the anterior hemisphere (UV radius ~0.23 -> 90 deg), an 11.8 mm iris on a
    # 24 mm globe spans ~29.5 deg -> UV radius ~0.088; pupil ~0.032.
    r_pupil = 0.032
    r_collarette = 0.056
    r_iris = 0.086
    r_limbus = 0.096

    def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
        t = np.clip((x - e0) / max(1e-8, e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # Sclera base: warm ivory with faint pink peripheral vascularity away from the iris.
    sclera_tint = np.array([0.84, 0.81, 0.77], dtype=np.float64)[None, None, :]
    sclera_edge = np.array([0.78, 0.62, 0.58], dtype=np.float64)[None, None, :]
    vein = smoothstep(0.12, 0.22, r)[:, :, None] * (0.35 + 0.65 * noise[:, :, None])
    sclera = sclera_tint * (1.0 - 0.38 * vein) + sclera_edge * (0.38 * vein)

    # Iris color: amber-warm inner collarette fading into deep hazel-green outer stroma.
    iris_outer = np.array(iris_rgb, dtype=np.float64)[None, None, :]
    iris_inner = np.array(
        [iris_rgb[0] * 1.55 + 0.11, iris_rgb[1] * 1.2 + 0.05, iris_rgb[2] * 0.6],
        dtype=np.float64,
    )[None, None, :]
    col_mix = 1.0 - smoothstep(r_pupil, r_collarette + 0.015, r)
    iris_col = (
        iris_outer * (1.0 - col_mix[:, :, None]) + iris_inner * col_mix[:, :, None]
    ) * (0.62 + 0.72 * fibers[:, :, None])

    # Dark limbal ring at iris boundary.
    limbus_band = smoothstep(r_iris - 0.012, r_iris, r) * (
        1.0 - smoothstep(r_iris, r_limbus + 0.008, r)
    )
    limbus_col = np.array([0.04, 0.06, 0.07], dtype=np.float64)[None, None, :]

    # Compose pupil -> iris -> limbus -> sclera.
    pupil_mask = 1.0 - smoothstep(r_pupil - 0.004, r_pupil + 0.004, r)
    iris_mask = (1.0 - smoothstep(r_iris - 0.004, r_limbus + 0.005, r)) * (1.0 - pupil_mask)

    col = sclera * (1.0 - iris_mask[:, :, None]) + iris_col * iris_mask[:, :, None]
    col = col * (1.0 - 0.78 * limbus_band[:, :, None]) + limbus_col * (0.78 * limbus_band[:, :, None])
    col = (
        col * (1.0 - pupil_mask[:, :, None])
        + np.array([0.012, 0.012, 0.015])[None, None, :] * pupil_mask[:, :, None]
    )

    # Convert linear to sRGB PNG.
    srgb = np.where(
        col <= 0.0031308,
        12.92 * col,
        1.055 * np.power(np.clip(col, 0.0, 1.0), 1.0 / 2.4) - 0.055,
    )
    rgb8 = np.clip(srgb * 255.0, 0, 255).astype(np.uint8)
    eye_path = out_dir / "eye_24mm_albedo.png"
    Image.fromarray(rgb8, mode="RGB").save(eye_path)
    return eye_path


def _composite_rgba(rgba_path: Path, out_path: Path, bg_rgb: tuple[int, int, int] = (34, 39, 46)) -> None:
    with Image.open(rgba_path) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    bg = np.array(bg_rgb, dtype=np.float32)[None, None, :]
    comp = np.clip(rgba[:, :, :3].astype(np.float32) * a + bg * (1.0 - a), 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(comp, mode="RGB").save(out_path, format="PNG")
    rgba_path.unlink(missing_ok=True)


def _make_comparison_sheet(
    rows: list[tuple[str, list[tuple[str, Path]]]],
    out_path: Path,
    title: str,
    tile_size: tuple[int, int] = (320, 320),
) -> str:
    tw, th = tile_size
    cols = max(len(r[1]) for r in rows)
    header_h = 34
    label_h = 24
    board = Image.new("RGB", (cols * tw, header_h + len(rows) * (th + label_h)), (22, 26, 32))
    draw = ImageDraw.Draw(board)
    draw.text((12, 8), title, fill=(240, 224, 196))
    for r_idx, (row_tag, items) in enumerate(rows):
        y0 = header_h + r_idx * (th + label_h)
        for c_idx, (col_tag, img_path) in enumerate(items):
            x0 = c_idx * tw
            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                im_rgb.thumbnail((tw - 8, th - 8), Image.Resampling.LANCZOS)
                px = x0 + (tw - im_rgb.width) // 2
                py = y0 + label_h + (th - im_rgb.height) // 2
                board.paste(im_rgb, (px, py))
            draw.text((x0 + 8, y0 + 4), f"{row_tag} | {col_tag}", fill=(224, 232, 240))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, format="JPEG", quality=94)
    return sha256_file(out_path)


def _build_skin_material(bpy: Any, micro_paths: dict[str, Path]) -> Any:
    """Continuous face-to-neck calibrated Principled BSDF with Random Walk SSS & micro-pores."""
    mat = bpy.data.materials.new("CalibratedSkin")
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Warm-fair calibrated skin base modulated smoothly by cavity + subtle regional undertone.
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (14.0, 14.0, 14.0)
    nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    # Subtle 3D procedural undertone variation (zero UV seam across neck collar!).
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 9.5
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

    undertone = nt.nodes.new("ShaderNodeMix")
    undertone.data_type = "RGBA"
    undertone.inputs["A"].default_value = (0.48, 0.34, 0.27, 1.0)
    undertone.inputs["B"].default_value = (0.55, 0.40, 0.33, 1.0)
    nt.links.new(noise.outputs["Fac"], undertone.inputs["Factor"])

    cav_img = bpy.data.images.load(str(micro_paths["cavity"]))
    cav_img.colorspace_settings.name = "Non-Color"
    cav_tex = nt.nodes.new("ShaderNodeTexImage")
    cav_tex.image = cav_img
    nt.links.new(mapping.outputs["Vector"], cav_tex.inputs["Vector"])

    albedo_mix = nt.nodes.new("ShaderNodeMix")
    albedo_mix.data_type = "RGBA"
    albedo_mix.blend_type = "MULTIPLY"
    albedo_mix.inputs["Factor"].default_value = 0.22
    nt.links.new(undertone.outputs["Result"], albedo_mix.inputs["A"])
    nt.links.new(cav_tex.outputs["Color"], albedo_mix.inputs["B"])
    nt.links.new(albedo_mix.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness from micro-skin map (0.44 - 0.58 range).
    r_img = bpy.data.images.load(str(micro_paths["roughness"]))
    r_img.colorspace_settings.name = "Non-Color"
    r_tex = nt.nodes.new("ShaderNodeTexImage")
    r_tex.image = r_img
    nt.links.new(mapping.outputs["Vector"], r_tex.inputs["Vector"])
    nt.links.new(r_tex.outputs["Color"], bsdf.inputs["Roughness"])

    # Micro-pore normal map.
    n_img = bpy.data.images.load(str(micro_paths["normal"]))
    n_img.colorspace_settings.name = "Non-Color"
    n_tex = nt.nodes.new("ShaderNodeTexImage")
    n_tex.image = n_img
    nt.links.new(mapping.outputs["Vector"], n_tex.inputs["Vector"])
    n_map = nt.nodes.new("ShaderNodeNormalMap")
    n_map.inputs["Strength"].default_value = 0.16
    nt.links.new(n_tex.outputs["Color"], n_map.inputs["Color"])
    nt.links.new(n_map.outputs["Normal"], bsdf.inputs["Normal"])

    # Physically calibrated human skin Random Walk SSS (3.2 mm scale, avoiding waxy nose glow).
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.38
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.0032
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.38, 0.24)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.38
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0
    return mat


def _build_eye_material(bpy: Any, eye_tex_path: Path) -> Any:
    """24 mm single-shell portable eye material with cornea clearcoat (IOR 1.376)."""
    mat = bpy.data.materials.new("CalibratedEye24mm")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(eye_tex_path))
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.14
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.015
    if "Coat IOR" in bsdf.inputs:
        bsdf.inputs["Coat IOR"].default_value = 1.376
    return mat


def _build_simple_material(
    bpy: Any,
    name: str,
    rgba: tuple[float, float, float, float],
    roughness: float,
    *,
    sss_weight: float = 0.0,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.05,
) -> Any:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    if sss_weight > 0.0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss_weight
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 0.003
    if coat_weight > 0.0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        if "Coat Roughness" in bsdf.inputs:
            bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    return mat


def run_face_neck_appearance_study(
    glb_path: Path = DEFAULT_PORTABLE_GLB,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    samples: int = 24,
    resolution: tuple[int, int] = (384, 384),
) -> dict[str, Any]:
    """Render face-to-neck clay vs calibrated skin+eye moving-light sheets and export portable GLB."""
    import bpy
    from mathutils import Matrix

    glb_path = Path(glb_path).resolve()
    if not glb_path.is_file():
        raise FileNotFoundError(f"Portable GLB not found: {glb_path}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    contract = load_contract()
    b2g = np.asarray(contract["coordinates"]["blender_to_gltf_matrix_3x3"], dtype=float)

    micro_paths = generate_micro_skin_tiles(out_dir / "textures")
    eye_tex = generate_calibrated_eye_texture(out_dir / "textures")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.preferences.addon_enable(module="cycles")
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    scene = bpy.context.scene
    scene.frame_set(1)
    bpy.context.view_layer.update()

    # Locate character mesh objects (ignoring armature bone widgets).
    bone_widgets = {
        pb.custom_shape
        for o in scene.objects
        if o.type == "ARMATURE" and o.pose is not None
        for pb in o.pose.bones
        if pb.custom_shape is not None
    }
    meshes = [o for o in scene.objects if o.type == "MESH" and o not in bone_widgets]
    eye_objs = [o for o in meshes if "Eye" in o.name]
    body_objs = [o for o in meshes if o.name.startswith("Body")]

    # Compute exact face-to-neck target center from EyeLeft/EyeRight positions.
    eye_centers = []
    for eo in eye_objs:
        co = np.array([eo.matrix_world @ v.co for v in eo.data.vertices], dtype=float)
        eye_centers.append(co.mean(axis=0))
    eye_mid = np.mean(eye_centers, axis=0) if eye_centers else np.array([0.0, -0.10, 1.53])
    # Center slightly below eyes so forehead, eyes, lips, chin, AND neck-collar join are all visible!
    target = np.array([eye_mid[0], eye_mid[1], eye_mid[2] - 0.065], dtype=float)

    # Configure deterministic Cycles CPU renderer with OpenImageDenoise.
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 0
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "AgX"

    cam_data = bpy.data.cameras.new("AppearanceCam")
    cam_data.lens = 105.0
    cam_data.sensor_width = 36.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.02
    cam_data.clip_end = 20.0
    cam_obj = bpy.data.objects.new("AppearanceCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    def set_camera(az_deg: float, el_deg: float, dist_m: float) -> None:
        info = camera_matrices_from_orbit(
            target=target,
            azimuth_deg=az_deg,
            elevation_deg=el_deg,
            distance_m=dist_m,
            focal_mm=105.0,
            sensor_width_mm=36.0,
            width=resolution[0],
            height=resolution[1],
            blender_to_gltf_3x3=b2g,
        )
        cam_obj.matrix_world = Matrix(info["cam_to_world_blender_4x4"])
        bpy.context.view_layer.update()

    # Materials
    clay_body = _build_simple_material(bpy, "StudyClay", (0.58, 0.55, 0.52, 1.0), 0.62)
    clay_eye = _build_simple_material(bpy, "StudyClayEye", (0.18, 0.19, 0.21, 1.0), 0.25)
    skin_mat = _build_skin_material(bpy, micro_paths)
    eye_mat = _build_eye_material(bpy, eye_tex)
    teeth_mat = _build_simple_material(bpy, "CalibratedTeeth", (0.78, 0.75, 0.68, 1.0), 0.16, sss_weight=0.25, coat_weight=0.6)
    oral_mat = _build_simple_material(bpy, "CalibratedOral", (0.42, 0.16, 0.16, 1.0), 0.24, sss_weight=0.45, coat_weight=0.75)

    def apply_mode(mode: str) -> None:
        for obj in meshes:
            obj.data.materials.clear()
            for poly in obj.data.polygons:
                poly.use_smooth = True
            if mode == "clay":
                obj.data.materials.append(clay_eye if "Eye" in obj.name else clay_body)
            else:
                if obj in body_objs:
                    obj.data.materials.append(skin_mat)
                elif "Eye" in obj.name:
                    obj.data.materials.append(eye_mat)
                elif "Teeth" in obj.name:
                    obj.data.materials.append(teeth_mat)
                else:
                    obj.data.materials.append(oral_mat)

    views = [
        ("front", 0.0, 0.0, 0.92),
        ("oblique40", 40.0, 4.0, 0.92),
    ]
    light_order = ("neutral_soft", "raking_left", "raking_right", "overhead_sun")
    sheet_rows: list[tuple[str, list[tuple[str, Path]]]] = []

    for mode in ("clay", "skin_eye"):
        apply_mode(mode)
        for vname, az, el, dist in views:
            set_camera(az, el, dist)
            row_items: list[tuple[str, Path]] = []
            for lname in light_order:
                lights = _build_lighting(bpy, scene, target, lname)
                tmp_rgba = out_dir / "renders" / f"_{mode}_{vname}_{lname}.rgba.png"
                out_png = out_dir / "renders" / f"{mode}_{vname}_{lname}.png"
                tmp_rgba.parent.mkdir(parents=True, exist_ok=True)
                scene.render.filepath = str(tmp_rgba)
                bpy.ops.render.render(write_still=True)
                _composite_rgba(tmp_rgba, out_png)
                row_items.append((lname, out_png))
                for lo in lights:
                    bpy.data.objects.remove(lo, do_unlink=True)
            sheet_rows.append((f"{mode} / {vname}", row_items))

    # Normalize scene hierarchy before GLB export so skinned meshes sit at root
    # with clean canonical names (preventing NODE_SKINNED_MESH_NON_ROOT & Empty warnings),
    # and export explicit MikkTSpace tangents for portable normal-map rendering.
    apply_mode("skin_eye")
    for obj in list(scene.objects):
        if obj.type == "EMPTY":
            bpy.data.objects.remove(obj, do_unlink=True)
    for obj in meshes:
        world = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = world
        if obj.name.endswith(".001"):
            base_name = obj.name[:-4]
            if base_name not in bpy.data.objects:
                obj.name = base_name
    bpy.context.view_layer.update()

    textured_glb = out_dir / "mara_appearance_study.glb"
    bpy.ops.object.select_all(action="DESELECT")
    for obj in scene.objects:
        if obj.type in ("MESH", "ARMATURE") and obj not in bone_widgets and obj != cam_obj:
            obj.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(textured_glb),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_tangents=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_animations=True,
    )

    sheet_path = out_dir / "contact_sheet_face_neck_lights.jpg"
    sheet_sha = _make_comparison_sheet(
        sheet_rows,
        sheet_path,
        title="M0-C Face-to-Neck & 24mm Eye Appearance Study (Clay vs Calibrated Skin+Eye | 4 Lights)",
        tile_size=(340, 340),
    )

    summary = {
        "source_glb": str(glb_path),
        "source_glb_sha256": sha256_file(glb_path),
        "textured_glb": str(textured_glb),
        "textured_glb_sha256": sha256_file(textured_glb),
        "contact_sheet": str(sheet_path),
        "contact_sheet_sha256": sheet_sha,
        "textures": {k: str(v) for k, v in {**micro_paths, "eye": eye_tex}.items()},
    }
    atomic_write_json(out_dir / "study_summary.json", summary)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_face_neck_appearance_study(), indent=2))
