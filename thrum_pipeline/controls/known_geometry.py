"""Deterministic known-geometry 3D control set rendered from CC0 human meshes.

Generates ground-truth 3D meshes, exact camera intrinsics/extrinsics (in both
Blender +Z-up and glTF +Y-up frames), alpha-derived silhouette masks, 6 fitting
cameras + 2 held-out unfamiliar check cameras + 4 lighting presets, labeled
contact sheets, and strict contract-validated stage/provenance manifests under
``workspace/controls/``.

Runs 100% locally and offline using Blender ``bpy`` Cycles CPU with zero paid
API calls.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..contract import (
    ROOT,
    assert_not_holdout,
    load_contract,
    validate_provenance_manifest,
    validate_stage_manifest,
)
from ..receipts import atomic_write_bytes, atomic_write_json, sha256_file

DEFAULT_SOURCE_BLEND = ROOT / ".cache" / "sculpt98" / "library" / "human-base.blend"
DEFAULT_OUTPUT_ROOT = ROOT / "workspace" / "controls"


@dataclass(frozen=True)
class ControlSubjectSpec:
    subject_id: str
    body_object: str
    eye_objects: tuple[str, str]
    description: str


DEFAULT_SUBJECTS: tuple[ControlSubjectSpec, ...] = (
    ControlSubjectSpec(
        subject_id="control_female",
        body_object="GEO-body_female_realistic",
        eye_objects=(
            "GEO-body_female_realistic.eye.L",
            "GEO-body_female_realistic.eye.R",
        ),
        description="CC0 Blender Studio v1.4.1 realistic female base mesh (normalized metres)",
    ),
    ControlSubjectSpec(
        subject_id="control_male",
        body_object="GEO-body_male_realistic",
        eye_objects=(
            "GEO-body_male_realistic.eye.L",
            "GEO-body_male_realistic.eye.R",
        ),
        description="CC0 Blender Studio v1.4.1 realistic male base mesh (normalized metres)",
    ),
)

# Subject faces -Y in Blender (+Z up). Azimuth 0° looks from -Y toward origin;
# positive azimuth orbits toward subject's anatomical left (+X).
FITTING_CAMERAS: dict[str, dict[str, Any]] = {
    "front": {"azimuth_deg": 0.0, "elevation_deg": 0.0, "framing": "full"},
    "left45": {"azimuth_deg": 45.0, "elevation_deg": 0.0, "framing": "full"},
    "right45": {"azimuth_deg": -45.0, "elevation_deg": 0.0, "framing": "full"},
    "left90": {"azimuth_deg": 90.0, "elevation_deg": 0.0, "framing": "full"},
    "right90": {"azimuth_deg": -90.0, "elevation_deg": 0.0, "framing": "full"},
    "rear": {"azimuth_deg": 180.0, "elevation_deg": 0.0, "framing": "full"},
}

UNFAMILIAR_CAMERAS: dict[str, dict[str, Any]] = {
    "high35": {"azimuth_deg": 35.0, "elevation_deg": 28.0, "framing": "full"},
    "low20": {"azimuth_deg": -30.0, "elevation_deg": -16.0, "framing": "full"},
}

HEAD_CAMERAS: dict[str, dict[str, Any]] = {
    "head_front": {"azimuth_deg": 0.0, "elevation_deg": 0.0, "framing": "head"},
    "head_left45": {"azimuth_deg": 45.0, "elevation_deg": 0.0, "framing": "head"},
    "head_right90": {"azimuth_deg": -90.0, "elevation_deg": 0.0, "framing": "head"},
}

# Each preset defines area/sun light tuples: (name, type, azimuth_deg, elev_deg, energy, size, color_rgb)
LIGHTING_PRESETS: dict[str, dict[str, Any]] = {
    "neutral_soft": {
        "world_strength": 0.35,
        "lights": [
            ("key", "AREA", 32.0, 28.0, 220.0, 2.2, (1.0, 0.97, 0.94)),
            ("fill", "AREA", -42.0, 14.0, 95.0, 2.8, (0.91, 0.95, 1.0)),
            ("rim", "AREA", 155.0, 32.0, 110.0, 1.8, (0.96, 0.98, 1.0)),
        ],
    },
    "raking_left": {
        "world_strength": 0.08,
        "lights": [
            ("key", "AREA", 82.0, 18.0, 360.0, 0.9, (1.0, 0.95, 0.90)),
            ("fill", "AREA", -70.0, 10.0, 22.0, 2.5, (0.85, 0.91, 1.0)),
        ],
    },
    "raking_right": {
        "world_strength": 0.08,
        "lights": [
            ("key", "AREA", -82.0, 18.0, 360.0, 0.9, (1.0, 0.95, 0.90)),
            ("fill", "AREA", 70.0, 10.0, 22.0, 2.5, (0.85, 0.91, 1.0)),
        ],
    },
    "overhead_sun": {
        "world_strength": 0.14,
        "lights": [
            ("sun", "SUN", 15.0, 68.0, 3.6, 0.08, (1.0, 0.98, 0.93)),
            ("bounce", "AREA", 0.0, -55.0, 45.0, 3.0, (0.88, 0.90, 0.94)),
        ],
    },
}


def camera_matrices_from_orbit(
    target: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float,
    distance_m: float,
    focal_mm: float,
    sensor_width_mm: float,
    width: int,
    height: int,
    blender_to_gltf_3x3: np.ndarray,
) -> dict[str, Any]:
    """Compute exact camera-to-world, world-to-camera, and pinhole K matrices.

    Convention: Blender world (+Z up, subject faces -Y); camera local looks
    along -Z with +Y up and +X right.
    """
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    # Camera direction from target (at az=0, el=0 -> (0, -1, 0))
    dir_vec = np.array(
        [
            math.sin(az) * math.cos(el),
            -math.cos(az) * math.cos(el),
            math.sin(el),
        ],
        dtype=float,
    )
    cam_pos = np.asarray(target, dtype=float) + dir_vec * float(distance_m)
    forward = (np.asarray(target, dtype=float) - cam_pos)
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)

    # Blender camera basis: X=right, Y=up, Z=-forward
    c2w_bl = np.eye(4, dtype=float)
    c2w_bl[:3, 0] = right
    c2w_bl[:3, 1] = up
    c2w_bl[:3, 2] = -forward
    c2w_bl[:3, 3] = cam_pos
    w2c_bl = np.linalg.inv(c2w_bl)

    b2g = np.eye(4, dtype=float)
    b2g[:3, :3] = np.asarray(blender_to_gltf_3x3, dtype=float)
    c2w_gltf = b2g @ c2w_bl
    w2c_gltf = np.linalg.inv(c2w_gltf)

    # Blender HORIZONTAL/AUTO sensor fit: focal length uses max(width, height) when AUTO,
    # so we enforce sensor_fit='HORIZONTAL' and fx = fy = focal_mm / sensor_width_mm * width.
    fx = (float(focal_mm) / float(sensor_width_mm)) * float(width)
    fy = fx
    cx = width * 0.5
    cy = height * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)

    return {
        "azimuth_deg": float(azimuth_deg),
        "elevation_deg": float(elevation_deg),
        "distance_m": float(distance_m),
        "focal_length_mm": float(focal_mm),
        "sensor_width_mm": float(sensor_width_mm),
        "sensor_fit": "HORIZONTAL",
        "width": int(width),
        "height": int(height),
        "target_blender_m": [float(v) for v in target],
        "camera_position_blender_m": [float(v) for v in cam_pos],
        "intrinsics_K": K.tolist(),
        "cam_to_world_blender_4x4": c2w_bl.tolist(),
        "world_to_cam_blender_4x4": w2c_bl.tolist(),
        "cam_to_world_gltf_4x4": c2w_gltf.tolist(),
        "world_to_cam_gltf_4x4": w2c_gltf.tolist(),
    }


def _make_clay_material(bpy: Any, name: str, color: tuple[float, float, float], roughness: float) -> Any:
    mat = bpy.data.materials.new(name=name)
    if not getattr(mat, "use_nodes", True):
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        nt.nodes.clear()
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35
    return mat


def _build_lighting(bpy: Any, scene: Any, target: np.ndarray, preset_name: str) -> list[Any]:
    preset = LIGHTING_PRESETS[preset_name]
    if scene.world is None:
        scene.world = bpy.data.worlds.new("ControlWorld")
    if not getattr(scene.world, "use_nodes", True):
        scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.85, 0.88, 0.92, 1.0)
        bg.inputs["Strength"].default_value = float(preset["world_strength"])

    from mathutils import Vector

    created = []
    target_v = Vector((float(target[0]), float(target[1]), float(target[2])))
    radius = 3.2
    for lname, ltype, az_deg, el_deg, energy, size, rgb in preset["lights"]:
        ldata = bpy.data.lights.new(name=f"{preset_name}_{lname}", type=ltype)
        ldata.energy = float(energy)
        ldata.color = rgb
        if ltype == "AREA":
            ldata.size = float(size)
        elif ltype == "SUN":
            ldata.angle = float(size)
        lobj = bpy.data.objects.new(name=f"{preset_name}_{lname}", object_data=ldata)
        scene.collection.objects.link(lobj)
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        d = Vector(
            (
                math.sin(az) * math.cos(el),
                -math.cos(az) * math.cos(el),
                math.sin(el),
            )
        )
        lobj.location = target_v + d * radius
        direction = (target_v - lobj.location).normalized()
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        created.append(lobj)
    return created


def _composite_and_save_mask(
    rgba_path: Path,
    rgb_out_path: Path,
    mask_out_path: Path,
    bg_rgb: tuple[int, int, int] = (43, 49, 58),
) -> tuple[str, str]:
    """Split a film-transparent RGBA Cycles render into RGB + binary mask PNGs."""
    with Image.open(rgba_path) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    bg = np.array(bg_rgb, dtype=np.float32)[None, None, :]
    comp = np.clip(rgba[:, :, :3].astype(np.float32) * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    mask = np.where(rgba[:, :, 3] >= 128, 255, 0).astype(np.uint8)

    rgb_out_path.parent.mkdir(parents=True, exist_ok=True)
    mask_out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(comp, mode="RGB").save(rgb_out_path, format="PNG")
    Image.fromarray(mask, mode="L").save(mask_out_path, format="PNG")
    rgba_path.unlink(missing_ok=True)
    return sha256_file(rgb_out_path), sha256_file(mask_out_path)


def _make_contact_sheet(
    items: list[tuple[str, Path]],
    out_path: Path,
    *,
    cols: int = 4,
    tile_size: tuple[int, int] = (320, 440),
    title: str = "",
) -> str:
    tw, th = tile_size
    header_h = 34 if title else 0
    label_h = 26
    rows = max(1, math.ceil(len(items) / cols))
    board = Image.new("RGB", (cols * tw, header_h + rows * (th + label_h)), (24, 28, 34))
    draw = ImageDraw.Draw(board)
    if title:
        draw.text((12, 8), title, fill=(240, 224, 196))
    for idx, (label, img_path) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = c * tw
        y0 = header_h + r * (th + label_h)
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            im_rgb.thumbnail((tw - 8, th - 8), Image.Resampling.LANCZOS)
            px = x0 + (tw - im_rgb.width) // 2
            py = y0 + label_h + (th - im_rgb.height) // 2
            board.paste(im_rgb, (px, py))
        draw.text((x0 + 10, y0 + 5), label, fill=(224, 232, 240))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, format="JPEG", quality=93)
    return sha256_file(out_path)


def build_control_subject(
    spec: ControlSubjectSpec,
    *,
    source_blend: Path = DEFAULT_SOURCE_BLEND,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    samples: int = 16,
    full_resolution: tuple[int, int] = (384, 576),
    head_resolution: tuple[int, int] = (384, 384),
) -> dict[str, Any]:
    """Build one normalized CC0 control subject with ground-truth mesh & renders."""
    assert_not_holdout(spec.subject_id)
    source_blend = Path(source_blend)
    if not source_blend.is_file():
        raise FileNotFoundError(f"CC0 source blend not found: {source_blend}")

    import bpy
    from mathutils import Matrix

    contract = load_contract()
    b2g = np.asarray(contract["coordinates"]["blender_to_gltf_matrix_3x3"], dtype=float)
    out_dir = Path(output_root) / spec.subject_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Start from a completely clean factory scene and append only the target objects.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.preferences.addon_enable(module="cycles")
    scene = bpy.context.scene

    wanted = [spec.body_object, *spec.eye_objects]
    with bpy.data.libraries.load(str(source_blend), link=False) as (data_from, data_to):
        missing = [name for name in wanted if name not in data_from.objects]
        if missing:
            raise ValueError(f"Objects missing from {source_blend}: {missing}")
        data_to.objects = wanted

    loaded_objs = []
    for obj in data_to.objects:
        if obj is not None:
            scene.collection.objects.link(obj)
            # Clear invalid drivers/modifiers from the source library cleanly; keep
            # Multires at level 1 for crisp clay silhouette without altering topology.
            if obj.animation_data is not None:
                obj.animation_data_clear()
            for mod in list(obj.modifiers):
                if mod.type == "MULTIRES":
                    mod.levels = 1
                    mod.render_levels = 1
                    mod.sculpt_levels = 1
                else:
                    obj.modifiers.remove(mod)
            loaded_objs.append(obj)

    body = bpy.data.objects[spec.body_object]
    eyes = [bpy.data.objects[name] for name in spec.eye_objects]

    # Measure body world bounds and normalize so X/Y are centered and feet rest at Z=0.
    depsgraph = bpy.context.evaluated_depsgraph_get()
    body_eval = body.evaluated_get(depsgraph)
    body_mesh_eval = body_eval.to_mesh()
    raw_verts = np.array([body.matrix_world @ v.co for v in body_mesh_eval.vertices], dtype=float)
    body_eval.to_mesh_clear()

    cx = 0.5 * (float(raw_verts[:, 0].min()) + float(raw_verts[:, 0].max()))
    cy = 0.5 * (float(raw_verts[:, 1].min()) + float(raw_verts[:, 1].max()))
    z_min = float(raw_verts[:, 2].min())
    shift = np.array([-cx, -cy, -z_min], dtype=float)

    for obj in [body, *eyes]:
        obj.parent = None
        obj.matrix_world = Matrix.Translation(tuple(shift)) @ obj.matrix_world

    # Assign neutral clay material to body and darker satin clay to eyes,
    # and normalize any authoring UDIM UVs into [0, 1]^2 for glTF contract compliance.
    clay_mat = _make_clay_material(bpy, "ControlClay", (0.58, 0.55, 0.52), 0.62)
    eye_mat = _make_clay_material(bpy, "ControlEyeClay", (0.16, 0.17, 0.19), 0.25)
    for obj, mat in [(body, clay_mat), *((e, eye_mat) for e in eyes)]:
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        for poly in obj.data.polygons:
            poly.use_smooth = True
        for uv_layer in obj.data.uv_layers:
            if not uv_layer.data:
                continue
            coords = np.empty(len(uv_layer.data) * 2, dtype=np.float64)
            uv_layer.data.foreach_get("uv", coords)
            uv = coords.reshape(-1, 2)
            lo = uv.min(axis=0)
            hi = uv.max(axis=0)
            span = np.where((hi - lo) > 1e-8, hi - lo, 1.0)
            uv_norm = (uv - lo) / span
            uv_layer.data.foreach_set("uv", uv_norm.ravel())

    # Extract normalized ground-truth triangulated mesh (base cage + evaluated render mesh).
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    body_eval = body.evaluated_get(depsgraph)
    eval_mesh = body_eval.to_mesh()
    eval_mesh.calc_loop_triangles()
    gt_verts_bl = np.array([body.matrix_world @ v.co for v in eval_mesh.vertices], dtype=np.float64)
    gt_tris = np.array([list(lt.vertices) for lt in eval_mesh.loop_triangles], dtype=np.int32)
    body_eval.to_mesh_clear()

    gt_verts_gltf = gt_verts_bl @ b2g.T
    bbox_min = gt_verts_bl.min(axis=0)
    bbox_max = gt_verts_bl.max(axis=0)
    height_m = float(bbox_max[2] - bbox_min[2])

    gt_npz_path = out_dir / "ground_truth_mesh.npz"
    np.savez_compressed(
        gt_npz_path,
        vertices_blender_m=gt_verts_bl,
        vertices_gltf_m=gt_verts_gltf,
        triangles=gt_tris,
        bbox_min_blender_m=bbox_min,
        bbox_max_blender_m=bbox_max,
    )

    # Also export a clean ground-truth GLB for direct 3D overlay / reload checks.
    gt_glb_path = out_dir / "ground_truth.glb"
    bpy.ops.object.select_all(action="DESELECT")
    for obj in [body, *eyes]:
        obj.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(gt_glb_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials="EXPORT",
    )

    # Configure deterministic Cycles CPU renderer with OpenImageDenoise.
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 0
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "AgX"

    cam_data = bpy.data.cameras.new("ControlCam")
    cam_data.lens = 85.0
    cam_data.sensor_width = 36.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.05
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("ControlCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    full_target = np.array([0.0, 0.0, 0.50 * height_m], dtype=float)
    head_target = np.array([0.0, 0.0, 0.905 * height_m], dtype=float)
    full_distance = max(2.8, height_m * 1.95)
    head_distance = max(0.85, height_m * 0.52)

    cameras_meta: dict[str, Any] = {}
    outputs_hashes: dict[str, str] = {
        "ground_truth_mesh.npz": sha256_file(gt_npz_path),
        "ground_truth.glb": sha256_file(gt_glb_path),
    }

    def render_shot(
        shot_name: str,
        az_deg: float,
        el_deg: float,
        framing: str,
        light_name: str,
        split: str,
    ) -> Path:
        res_w, res_h = full_resolution if framing == "full" else head_resolution
        target = full_target if framing == "full" else head_target
        dist = full_distance if framing == "full" else head_distance
        focal = 85.0 if framing == "full" else 105.0

        cam_data.lens = focal
        scene.render.resolution_x = res_w
        scene.render.resolution_y = res_h
        scene.render.resolution_percentage = 100

        cam_info = camera_matrices_from_orbit(
            target=target,
            azimuth_deg=az_deg,
            elevation_deg=el_deg,
            distance_m=dist,
            focal_mm=focal,
            sensor_width_mm=36.0,
            width=res_w,
            height=res_h,
            blender_to_gltf_3x3=b2g,
        )
        cam_obj.matrix_world = Matrix(cam_info["cam_to_world_blender_4x4"])
        bpy.context.view_layer.update()

        tmp_rgba = out_dir / "views" / f"_{shot_name}.rgba.png"
        rgb_rel = f"views/{shot_name}.png"
        mask_rel = f"masks/{shot_name}.png"
        tmp_rgba.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(tmp_rgba)
        bpy.ops.render.render(write_still=True)

        rgb_sha, mask_sha = _composite_and_save_mask(
            tmp_rgba, out_dir / rgb_rel, out_dir / mask_rel
        )
        outputs_hashes[rgb_rel] = rgb_sha
        outputs_hashes[mask_rel] = mask_sha
        cameras_meta[shot_name] = {
            **cam_info,
            "split": split,
            "framing": framing,
            "lighting": light_name,
            "image": rgb_rel,
            "mask": mask_rel,
        }
        return out_dir / rgb_rel

    # 1. Render 6 fitting cameras + 2 unfamiliar check cameras + 3 head views under neutral_soft.
    neutral_lights = _build_lighting(bpy, scene, full_target, "neutral_soft")
    view_tiles: list[tuple[str, Path]] = []
    for name, cfg in FITTING_CAMERAS.items():
        img = render_shot(name, cfg["azimuth_deg"], cfg["elevation_deg"], cfg["framing"], "neutral_soft", "fitting")
        view_tiles.append((f"fit: {name}", img))
    for name, cfg in UNFAMILIAR_CAMERAS.items():
        img = render_shot(name, cfg["azimuth_deg"], cfg["elevation_deg"], cfg["framing"], "neutral_soft", "unfamiliar_check")
        view_tiles.append((f"check: {name}", img))
    for name, cfg in HEAD_CAMERAS.items():
        img = render_shot(name, cfg["azimuth_deg"], cfg["elevation_deg"], cfg["framing"], "neutral_soft", "head_check")
        view_tiles.append((f"head: {name}", img))
    for lobj in neutral_lights:
        bpy.data.objects.remove(lobj, do_unlink=True)

    # 2. Render 4 lighting presets across front & left45.
    light_tiles: list[tuple[str, Path]] = []
    for preset_name in LIGHTING_PRESETS:
        if preset_name == "neutral_soft":
            light_tiles.append((f"{preset_name} / front", out_dir / "views" / "front.png"))
            light_tiles.append((f"{preset_name} / left45", out_dir / "views" / "left45.png"))
            continue
        preset_lights = _build_lighting(bpy, scene, full_target, preset_name)
        for cam_name in ("front", "left45"):
            cfg = FITTING_CAMERAS[cam_name]
            shot = f"light_{preset_name}_{cam_name}"
            img = render_shot(
                shot,
                cfg["azimuth_deg"],
                cfg["elevation_deg"],
                cfg["framing"],
                preset_name,
                "lighting_check",
            )
            light_tiles.append((f"{preset_name} / {cam_name}", img))
        for lobj in preset_lights:
            bpy.data.objects.remove(lobj, do_unlink=True)

    # 3. Assemble labeled contact sheets for visual inspection.
    views_sheet_path = out_dir / "contact_sheet_views.jpg"
    lights_sheet_path = out_dir / "contact_sheet_lights.jpg"
    outputs_hashes["contact_sheet_views.jpg"] = _make_contact_sheet(
        view_tiles,
        views_sheet_path,
        cols=4,
        tile_size=(300, 420),
        title=f"{spec.subject_id} - Fitting (6) + Unfamiliar Check (2) + Head (3) | H={height_m:.3f}m",
    )
    outputs_hashes["contact_sheet_lights.jpg"] = _make_contact_sheet(
        light_tiles,
        lights_sheet_path,
        cols=4,
        tile_size=(300, 420),
        title=f"{spec.subject_id} - Lighting Calibration (4 presets x 2 angles)",
    )

    cameras_payload = {
        "contract_version": contract["contract_version"],
        "subject_id": spec.subject_id,
        "height_m": height_m,
        "vertex_count": int(len(gt_verts_bl)),
        "triangle_count": int(len(gt_tris)),
        "cameras": cameras_meta,
    }
    outputs_hashes["cameras.json"] = atomic_write_json(out_dir / "cameras.json", cameras_payload)

    source_sha = sha256_file(source_blend)
    try:
        source_rel = source_blend.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        source_rel = source_blend.name

    stage_manifest = {
        "contract_version": contract["contract_version"],
        "character_id": spec.subject_id,
        "stage": "known_geometry_control",
        "topology_version": "blender_studio_human_base_v1.4.1_subdiv1",
        "inputs": {source_rel: source_sha},
        "outputs": outputs_hashes,
    }
    validate_stage_manifest(stage_manifest)
    atomic_write_json(out_dir / "stage.json", stage_manifest)

    provenance_manifest = {
        "contract_version": contract["contract_version"],
        "character_id": spec.subject_id,
        "release_tier": "CC0-1.0-Public-Domain",
        "rights": {
            "development": "CC0-1.0",
            "editable_delivery": "CC0-1.0",
            "runtime_delivery": "CC0-1.0",
            "replay_distribution": "CC0-1.0",
        },
        "base_licenses": [
            {
                "name": "Blender Studio Human Base Meshes v1.4.1",
                "license": "CC0-1.0",
                "source_object": spec.body_object,
            }
        ],
        "assets": [
            {
                "path": source_rel,
                "source": "Blender Studio Human Base Meshes v1.4.1",
                "license": "CC0-1.0",
                "sha256": source_sha,
            },
            {
                "path": "ground_truth.glb",
                "source": f"derived_from:{spec.body_object}",
                "license": "CC0-1.0",
                "sha256": outputs_hashes["ground_truth.glb"],
            },
            {
                "path": "ground_truth_mesh.npz",
                "source": f"derived_from:{spec.body_object}",
                "license": "CC0-1.0",
                "sha256": outputs_hashes["ground_truth_mesh.npz"],
            },
        ],
    }
    validate_provenance_manifest(provenance_manifest)
    atomic_write_json(out_dir / "provenance.json", provenance_manifest)

    return {
        "subject_id": spec.subject_id,
        "output_dir": str(out_dir),
        "height_m": height_m,
        "vertex_count": int(len(gt_verts_bl)),
        "triangle_count": int(len(gt_tris)),
        "shot_count": len(cameras_meta),
        "views_sheet": str(views_sheet_path),
        "lights_sheet": str(lights_sheet_path),
    }


def build_default_control_set(
    *,
    source_blend: Path = DEFAULT_SOURCE_BLEND,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    samples: int = 24,
) -> list[dict[str, Any]]:
    """Build the 2 contrasting CC0 known-geometry controls (female + male)."""
    return [
        build_control_subject(
            spec,
            source_blend=source_blend,
            output_root=output_root,
            samples=samples,
        )
        for spec in DEFAULT_SUBJECTS
    ]


if __name__ == "__main__":
    summary = build_default_control_set()
    print(json.dumps(summary, indent=2))
