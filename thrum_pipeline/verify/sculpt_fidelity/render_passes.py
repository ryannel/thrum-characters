"""Asset-agnostic multi-pass Blender Cycles renderer for the Sculpt Fidelity Test Suite.

Renders pixel-aligned Clay, Camera-Space Normal (float32), Linear Metric Z-Depth (float32),
and Foreground Alpha Mask in a single Blender pass under either orthographic/telephoto
(matching Dec 18's turnaround cameras) or perspective pinhole cameras.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _setup_orbit_camera_blender(
    cam_obj: Any,
    cam_data: Any,
    cam_spec: dict[str, Any],
    *,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Configure a Blender camera object from either `ortho` or `pinhole` orbit parameters."""
    from mathutils import Vector

    if "target_blender_m" in cam_spec:
        target = np.asarray(cam_spec["target_blender_m"], dtype=np.float64)
    elif "target_gltf_m" in cam_spec:
        tg = np.asarray(cam_spec["target_gltf_m"], dtype=np.float64)
        target = np.array([tg[0], -tg[2], tg[1]], dtype=np.float64)
    else:
        raise KeyError("Camera spec must include `target_blender_m` or `target_gltf_m`")
    az = math.radians(float(cam_spec.get("azimuth_deg", 0.0)))
    el = math.radians(float(cam_spec.get("elevation_deg", 0.0)))
    dist = float(cam_spec.get("distance_m", 1.5))

    dir_vec = np.array(
        [math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)],
        dtype=np.float64,
    )
    cam_pos = target + dir_vec * dist
    fwd = target - cam_pos
    fwd /= max(1e-12, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= max(1e-12, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    up /= max(1e-12, float(np.linalg.norm(up)))

    cam_obj.location = Vector(cam_pos.tolist())
    look = Vector(target.tolist()) - cam_obj.location
    cam_obj.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()

    mode = str(cam_spec.get("camera_mode", "pinhole")).lower()
    if mode == "ortho":
        cam_data.type = "ORTHO"
        ortho_scale = float(cam_spec["ortho_scale_m"])
        cam_data.ortho_scale = ortho_scale
        cam_data.sensor_fit = "HORIZONTAL"
        px_per_mm = float(width) / (ortho_scale * 1000.0)
    else:
        cam_data.type = "PERSP"
        focal_mm = float(cam_spec.get("focal_mm", 85.0))
        sensor_w = float(cam_spec.get("sensor_width_mm", 36.0))
        cam_data.lens = focal_mm
        cam_data.sensor_width = sensor_w
        cam_data.sensor_fit = "HORIZONTAL"
        px_per_mm = (focal_mm / sensor_w) * float(width) / (dist * 1000.0)

    cam_data.clip_start = 0.01
    cam_data.clip_end = 50.0
    return {
        "camera_mode": mode,
        "cam_pos": cam_pos,
        "right": right,
        "up": up,
        "fwd": fwd,
        "px_per_mm": float(px_per_mm),
        "width": int(width),
        "height": int(height),
    }


def _make_clay_material() -> Any:
    import bpy

    mat = bpy.data.materials.new("_SF_ClayMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.56, 0.55, 0.53, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.62
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.30
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_camera_normal_material() -> Any:
    """Emit exact camera-space unit normal mapped linearly `0.5 * N_cam + 0.5` (+X right, +Y up, +Z toward cam)."""
    import bpy

    mat = bpy.data.materials.new("_SF_NormalMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    n_geom = nt.nodes.new("ShaderNodeNewGeometry")
    n_xf = nt.nodes.new("ShaderNodeVectorTransform")
    n_xf.vector_type = "NORMAL"
    n_xf.convert_from = "WORLD"
    n_xf.convert_to = "CAMERA"
    n_map = nt.nodes.new("ShaderNodeVectorMath")
    n_map.operation = "MULTIPLY_ADD"
    # Cycles WORLD->CAMERA maps forward along +Z, so front-facing normals have negative Z;
    # negate Z so output follows right-handed (+X right, +Y up, +Z toward camera).
    n_map.inputs[1].default_value = (0.5, 0.5, -0.5)
    n_map.inputs[2].default_value = (0.5, 0.5, 0.5)
    n_emit = nt.nodes.new("ShaderNodeEmission")
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(n_geom.outputs["Normal"], n_xf.inputs["Vector"])
    nt.links.new(n_xf.outputs["Vector"], n_map.inputs[0])
    nt.links.new(n_map.outputs["Vector"], n_emit.inputs["Color"])
    nt.links.new(n_emit.outputs["Emission"], n_out.inputs["Surface"])
    return mat


def _make_camera_depth_material(z_min_m: float = 0.1, z_max_m: float = 6.0) -> Any:
    """Emit exact linear positive camera-space Z depth `(view_z - z_min) / (z_max - z_min)` in 16-bit PNG."""
    import bpy

    mat = bpy.data.materials.new("_SF_DepthMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    n_cam = nt.nodes.new("ShaderNodeCameraData")
    n_map = nt.nodes.new("ShaderNodeMapRange")
    n_map.clamp = True
    n_map.inputs["From Min"].default_value = float(z_min_m)
    n_map.inputs["From Max"].default_value = float(z_max_m)
    n_map.inputs["To Min"].default_value = 0.0
    n_map.inputs["To Max"].default_value = 1.0
    n_emit = nt.nodes.new("ShaderNodeEmission")
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(n_cam.outputs["View Z Depth"], n_map.inputs["Value"])
    nt.links.new(n_map.outputs["Result"], n_emit.inputs["Color"])
    nt.links.new(n_emit.outputs["Emission"], n_out.inputs["Surface"])
    return mat


def _add_raking_studio_lights(scene: Any, target: np.ndarray, scale_m: float) -> list[Any]:
    import bpy
    from mathutils import Vector

    # Add soft neutral studio world fill so clay shadows never crush to black
    world = bpy.data.worlds.new("_SF_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.14, 0.14, 0.15, 1.0)
        bg.inputs["Strength"].default_value = 1.0

    # Blender Area light power scales as distance^2; keep gentle sculptural raking contrast!
    d = max(0.8, scale_m * 1.4)
    lights = []
    specs = [
        ("_SF_Key", "AREA", (0.75 * d, -1.15 * d, 0.65 * d), 11.0 * d * d, 0.65 * d),
        ("_SF_Fill", "AREA", (-1.05 * d, -0.85 * d, 0.15 * d), 3.2 * d * d, 1.10 * d),
        ("_SF_Rim", "AREA", (-0.35 * d, 1.15 * d, 0.75 * d), 5.5 * d * d, 0.75 * d),
    ]
    tvec = Vector(target.tolist())
    for name, ltype, offset, energy, size in specs:
        ld = bpy.data.lights.new(name, type=ltype)
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = tvec + Vector(offset)
        lo.rotation_euler = (tvec - lo.location).to_track_quat("-Z", "Y").to_euler()
        lights.append(lo)
    return lights


def render_glb_fidelity_passes(
    glb_path: Path,
    views: list[dict[str, Any]],
    out_dir: Path,
    *,
    render_res: int = 512,
    clay_samples: int = 16,
    hide_hair_for_bare_refs: bool = False,
) -> dict[str, Any]:
    """Render pixel-aligned Clay, Camera-Space Normal, Metric Depth, and Mask for every view.

    Also extracts exact GLB geometry stats (vertices, triangles, non-finite count, bounding box).
    """
    import bpy

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    bpy.ops.import_scene.gltf(filepath=str(Path(glb_path).resolve()))
    deps = bpy.context.evaluated_depsgraph_get()

    hide_tokens = ("hair", "groom", "lash", "brow", "beard", "stubble", "strand", "card")
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    active_objs = []
    for obj in mesh_objs:
        lname = obj.name.lower()
        if hide_hair_for_bare_refs and any(tok in lname for tok in hide_tokens):
            obj.hide_render = True
            obj.hide_viewport = True
            continue
        active_objs.append(obj)

    # Extract exact world-space geometry health metrics
    all_v = []
    tri_count = 0
    degen_tris = 0
    for obj in active_objs:
        ev = obj.evaluated_get(deps)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        mw = obj.matrix_world
        verts = np.array([list(mw @ v.co) for v in me.vertices], dtype=np.float64)
        tris = np.array([list(t.vertices) for t in me.loop_triangles], dtype=np.int32)
        ev.to_mesh_clear()
        if len(verts):
            all_v.append(verts)
        if len(tris):
            tri_count += len(tris)
            e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
            e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
            areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
            degen_tris += int(np.sum(areas < 1e-12))

    v_all = np.vstack(all_v) if all_v else np.zeros((0, 3), dtype=np.float64)
    non_finite = int(np.sum(~np.isfinite(v_all)))
    bmin = v_all.min(axis=0) if len(v_all) else np.zeros(3)
    bmax = v_all.max(axis=0) if len(v_all) else np.zeros(3)
    center = 0.5 * (bmin + bmax)
    height_m = float(bmax[2] - bmin[2])

    geom_stats = {
        "vertex_count": int(len(v_all)),
        "triangle_count": int(tri_count),
        "non_finite_values": non_finite,
        "degenerate_triangles": degen_tris,
        "bbox_min_blender_m": [round(float(x), 5) for x in bmin],
        "bbox_max_blender_m": [round(float(x), 5) for x in bmax],
        "height_mm": round(height_m * 1000.0, 2),
    }

    cam_data = bpy.data.cameras.new("_SF_Cam")
    cam_obj = bpy.data.objects.new("_SF_Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Place lights around the first view's target so head-only crops on full-body meshes light cleanly!
    first_cam = views[0]["camera"] if views else {}
    if "target_blender_m" in first_cam:
        l_tgt = np.asarray(first_cam["target_blender_m"], dtype=np.float64)
    elif "target_gltf_m" in first_cam:
        tg = np.asarray(first_cam["target_gltf_m"], dtype=np.float64)
        l_tgt = np.array([tg[0], -tg[2], tg[1]], dtype=np.float64)
    else:
        l_tgt = center
    l_scale = float(first_cam.get("ortho_scale_m", first_cam.get("distance_m", max(0.3, height_m)) * 0.5))
    _add_raking_studio_lights(scene, l_tgt, max(0.25, l_scale))

    z_min_m, z_max_m = 0.05, max(5.0, height_m * 4.5 + 2.0)
    mat_clay = _make_clay_material()
    mat_norm = _make_camera_normal_material()
    mat_depth = _make_camera_depth_material(z_min_m, z_max_m)

    def _assign_mat(mat: Any) -> None:
        for obj in active_objs:
            obj.data.materials.clear()
            obj.data.materials.append(mat)

    rendered_views: dict[str, Any] = {}
    for vspec in views:
        vname = str(vspec["view_name"])
        if "render_width" in vspec and "render_height" in vspec:
            w = int(vspec["render_width"])
            h = int(vspec["render_height"])
        elif vspec.get("image_path") and Path(vspec["image_path"]).is_file():
            rw, rh = Image.open(vspec["image_path"]).size
            sc = float(render_res) / float(max(rw, rh))
            w = max(128, int(round(rw * sc)))
            h = max(128, int(round(rh * sc)))
        else:
            w = int(render_res)
            h = int(render_res)
        scene.render.resolution_x = w
        scene.render.resolution_y = h
        scene.render.resolution_percentage = 100

        cam_info = _setup_orbit_camera_blender(cam_obj, cam_data, vspec["camera"], width=w, height=h)

        # 1. Clay pass (Standard color management, raking studio light)
        _assign_mat(mat_clay)
        scene.cycles.samples = int(clay_samples)
        scene.render.image_settings.color_depth = "8"
        scene.view_settings.view_transform = "Standard"
        clay_path = out_dir / f"{vname}_clay.png"
        scene.render.filepath = str(clay_path)
        bpy.ops.render.render(write_still=True)

        # 2. Exact camera-space Normal pass (16-bit Raw, 1 sample)
        _assign_mat(mat_norm)
        scene.cycles.samples = 1
        scene.render.image_settings.color_depth = "16"
        scene.view_settings.view_transform = "Raw"
        norm_png = out_dir / f"{vname}_normal_raw.png"
        scene.render.filepath = str(norm_png)
        bpy.ops.render.render(write_still=True)

        # 3. Exact linear metric Depth pass (16-bit Raw, 1 sample)
        _assign_mat(mat_depth)
        depth_png = out_dir / f"{vname}_depth_raw.png"
        scene.render.filepath = str(depth_png)
        bpy.ops.render.render(write_still=True)

        # Decode 16-bit Normal & Depth back to exact float32 arrays + boolean mask
        import cv2

        clay_rgba = np.asarray(Image.open(clay_path).convert("RGBA"), dtype=np.uint8)
        mask = clay_rgba[..., 3] > 127
        # Composite clay onto clean neutral gray backdrop for landmark & visual display
        bg = np.full((h, w, 3), 186, dtype=np.float32)
        alpha = clay_rgba[..., 3:4].astype(np.float32) / 255.0
        clay_rgb = np.clip(clay_rgba[..., :3].astype(np.float32) * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
        Image.fromarray(clay_rgb).save(clay_path)

        n16 = cv2.imread(str(norm_png), cv2.IMREAD_UNCHANGED)  # BGRA uint16
        if n16 is not None and n16.ndim == 3:
            n_rgb = n16[..., [2, 1, 0]].astype(np.float32) / 65535.0
            n_vec = n_rgb * 2.0 - 1.0
            n_len = np.linalg.norm(n_vec, axis=-1, keepdims=True)
            n_unit = np.where(mask[..., None], n_vec / np.maximum(1e-6, n_len), 0.0).astype(np.float32)
        else:
            n_unit = np.zeros((h, w, 3), dtype=np.float32)

        d16 = cv2.imread(str(depth_png), cv2.IMREAD_UNCHANGED)
        if d16 is not None:
            d_chan = d16[..., 0] if d16.ndim == 3 else d16
            d_norm = d_chan.astype(np.float32) / 65535.0
            z_m = np.where(mask, z_min_m + d_norm * (z_max_m - z_min_m), np.nan).astype(np.float32)
        else:
            z_m = np.full((h, w), np.nan, dtype=np.float32)

        rendered_views[vname] = {
            "clay_path": str(clay_path),
            "clay_rgb": clay_rgb,
            "mask": mask,
            "normal_cam": n_unit,  # (H, W, 3) +X right, +Y up, +Z toward camera
            "depth_m": z_m,        # (H, W) linear distance from camera in metres (NaN outside mask)
            "camera_info": cam_info,
        }

    return {"geometry": geom_stats, "views": rendered_views}
