"""Path-traced review of the reloaded study masters. Scene changes are temporary."""

import time
import argparse
import numpy as np
from target import SUBJECT, HOME, digest, write
from inspect_master import open_file
from studio import mat
from master import AXES
import bpy
from mathutils import Vector


def place(obj, focus, offset):
    obj.location = Vector(AXES @ (focus + offset))
    obj.rotation_euler = Vector(-AXES @ offset).to_track_quat("-Z", "Y").to_euler()
    return obj


def lamp(scene, name, focus, direction, size, energy, colour=(1.0, 1.0, 1.0)):
    light = bpy.data.lights.new(name, "AREA")
    light.shape = "DISK"
    light.size = size
    light.energy = energy
    light.color = colour
    obj = bpy.data.objects.new(name, light)
    scene.collection.objects.link(obj)
    return place(obj, focus, direction)


def configure(scene, samples, side):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.use_denoising = samples < 64
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.026
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = side
    scene.render.resolution_y = int(side * 1.12)
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 8
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.25
    world = bpy.data.worlds.new("Slate")
    if not world.node_tree:
        world.use_nodes = True
    bg = next(i for i in world.node_tree.nodes if i.type == "BACKGROUND")
    bg.inputs[0].default_value = (0.042, 0.058, 0.079, 1.0)
    bg.inputs[1].default_value = 1.0
    scene.world = world
    for obj in list(scene.objects):
        if obj.type in ["LIGHT", "CAMERA"] or obj.name not in {
            "Master",
            "Deformation",
            "EyeLeft",
            "EyeRight",
            "Tongue",
            "Teeth",
        }:
            obj.hide_render = True
    camera = bpy.data.cameras.new("Study")
    eye = bpy.data.objects.new("Camera", camera)
    scene.collection.objects.link(eye)
    scene.camera = eye
    camera.type = "ORTHO"
    camera.clip_start = 0.01
    camera.clip_end = 6.0
    return eye


def registered_camera(scene, camera, part, key, src, size):
    from mathutils import Matrix
    from likeness import reload
    from harness.orbit import rotate
    from details import window, exposure
    from target import read, RAW
    from PIL import Image
    from bpy_extras.object_utils import world_to_camera_view

    data = np.load(HOME / src / "level0.npz")
    v = data["v"]
    floor = float(data["ground"]) if "ground" in data else v[:, 1].min()
    z = reload(v, HOME / "lenses")[key]
    sensor, offset = z.fitted()
    ob, c = sensor.view, sensor.cam
    R = rotate(c[None])[0]
    depth = 1.0 / c[6]
    if not 0.25 < depth < 1.0e4:
        raise ValueError("Check perspective")
    shift = np.array([0.0, -floor, 0.0])
    anchor = np.array([0.0, ob.height / 2, 0.0]) + shift - offset
    eye = anchor + R[2] * depth
    centre = ob.pixels(c[:2])
    w, h = scene.render.resolution_x, scene.render.resolution_y
    ref = window(key)
    # Use a calibrated face-local framing for both the raw pixels and the rendered mesh.
    # Freeze the crop on the pre-relief cage even when the profile of the nose changes.
    fixed = np.load(HOME / "vent9" / "level0.npz")["v"]
    p = z.raw(fixed)
    subject = 0.5 * (p[747, :2] + p[fixed[:, 1].argmax(), :2])
    subject[0] = (
        np.min(p[fixed[:, 1] > fixed[747, 1], 0])
        + np.max(p[fixed[:, 1] > fixed[747, 1], 0])
    ) * 0.5
    scale = (p[747, 1] - p[fixed[:, 1].argmax(), 1]) * 1.15 / h
    if part == "face":
        subject = 0.5 * (p[133, :2] + p[455, :2])
        scale *= 0.66
    elif part != "head":
        raise ValueError("Check portrait crop")
    receipt = exposure(read(HOME / "lock.json"), key)
    from harness.portrait import bounded_frame

    with Image.open(RAW / receipt["job"] / "image.png") as original:
        subject, scale = bounded_frame(
            subject, scale, (w, h), ref["box"], ob.size, original.size
        )
    camera.matrix_world = Matrix(AXES @ R.T).to_4x4()
    camera.location = Vector(AXES @ eye)
    cam = camera.data
    cam.type = "PERSP"
    cam.clip_end = depth + 5.0
    cam.sensor_fit = "HORIZONTAL"
    focal = depth * c[2] / ob.pitch / scale
    cam.lens = focal * cam.sensor_width / w
    cam.shift_x = float((subject[0] - centre[0]) / scale / w)
    cam.shift_y = float((centre[1] - subject[1]) / scale / w)
    bpy.context.view_layer.update()
    p = z.raw(v)
    errors = []
    for j in [133, 747, 455, 6785, 6853]:
        x, y, _ = world_to_camera_view(scene, camera, Vector(AXES @ (v[j] + shift)))
        real = np.array([(x - 0.5) * w, (0.5 - y) * h])
        errors.append(float(np.linalg.norm(real - (p[j, :2] - subject) / scale)))
    if max(errors) > 0.035:
        raise ValueError(("Projection error in pixels", errors))
    half = np.array([w, h]) * 0.5 * scale
    box = ref["box"]
    # A profile often extends beyond the landmark crop. Read its margin from
    # the same capture without inventing image pixels.
    rect = np.r_[subject + 0.5 - half, subject + 0.5 + half] * np.tile(
        (box[2:] - box[:2]) / ob.size, 2
    ) + np.tile(box[:2], 2)
    with Image.open(RAW / receipt["job"] / "image.png") as original:
        if np.min(rect[:2]) < 0 or (rect[2:] > original.size).any():
            raise ValueError(("Outside reference", rect))
        origin = np.maximum(np.floor(rect[:2]).astype(int) - 9, 0)
        end = np.minimum(np.ceil(rect[2:]).astype(int) + 9, original.size)
        image = original.crop(tuple(np.r_[origin, end])).convert("RGB")
        image = image.resize(
            (w, h), Image.Resampling.LANCZOS, box=tuple(rect - np.tile(origin, 2))
        )
    return R, image, errors


# Orthographic inspection in metres. Bone centres follow the action after reloading.
BODY_SHOTS = {
    # part: field of view, bone, fraction, side of bone, horizontal, vertical, depth
    "shoulders": (0.495, "Spine2", 0.46, 0, 0.0, 0.0),
    "scapula": (0.556, "Spine2", 0.02, 0, 0.0, 0.0),
    "elbow": (0.224, "LeftForeArm", 0.00, 1, 0.0, 0.0),
    "arm": (0.440, "LeftArm", 0.65, 1, -0.014, 0.0),
    "hand": (0.248, "LeftHand", 1.0, 1, 0.0, 0.0),
    "knee": (0.225, "LeftLeg", 0.03, 1, 0.0, 0.0),
    "knees": (0.395, "LeftLeg", 0.04, 0, 0.0, 0.0),
    "calf": (0.388, "LeftLeg", 0.49, 1, 0.0, 0.0),
    "ankle": (0.207, "LeftFoot", 0.05, 1, 0.018, 0.0),
    "midriff": (0.366, "Spine", 0.22, 0, 0.0, 0.04),
    "waist": (0.49, "Spine", 0.51, 0, 0.0, 0.0),
    "body": (1.84, "Hips", 0.0, 0, -0.076, 0.0),
}


def body_camera(rig, part):
    field, bone, t, side, dy, dz = BODY_SHOTS[part]
    b = rig.pose.bones[bone]
    point = np.array(rig.matrix_world @ b.head.lerp(b.tail, t)) @ AXES
    base = np.array(rig.matrix_world @ rig.pose.bones["Hips"].head) @ AXES
    point[0] = base[0] + side * (point[0] - base[0])
    return field, point + [0.0, dy, dz]


def run(
    label,
    tag="clay",
    yaw=0.0,
    pitch=0.0,
    light=-40.0,
    rise=31.0,
    size=620,
    samples=12,
    level=2,
    part="head",
    state="rest",
    camera_key="",
    source="vent9",
    frame=1,
    field_mm=0.0,
):
    options = locals().copy()
    out = HOME / label
    t = time.monotonic()
    if state == "rest":
        body, rig = open_file(out)
        bpy.context.scene.frame_set(frame)
    else:
        from perform import setup, actions, change

        keys, rig, v, tri, r = setup(out, level)
        change(keys, actions()[state])
        body = bpy.data.objects["Master"]
    detail = body.modifiers["Sculpt detail"]
    if not 0 <= level <= detail.total_levels:
        raise ValueError("Check detail level")
    detail.render_levels = level
    scene = bpy.context.scene
    camera = configure(scene, samples, size)
    iris = np.array(
        [
            np.array(bpy.data.objects["Eye" + s].matrix_world.translation) @ AXES
            for s in ["Left", "Right"]
        ]
    )
    centre = iris.mean(0)
    if not 1.4 < centre[1] < 1.8:
        raise ValueError(f"Optical centre {centre}")
    field, shift = {
        "feet": (0.330, [0.0, 0.078, 0.073]),
        "toes": (0.128, [0.091, 0.028, 0.177]),
        "sole": (0.28, [0.08, 0.026, 0.067]),
        "head": (0.278, [0.0, 0.002, -0.041]),
        "face": (0.193, [0.0, -0.03, -0.010]),
        "mouth": (0.078, [0.0, -0.062, 0.016]),
        "eye": (0.066, [0.031, 0.0, 0.016]),
        "nose": (0.069, [0.0, -0.037, 0.022]),
        "ear": (0.109, [0.075, -0.02, -0.054]),
        "neck": (0.244, [0.0, -0.116, -0.04]),
        "brow": (0.105, [0.021, 0.022, 0.005]),
    }.get(part, (None, [0, 0, 0]))
    target = centre + np.array(shift)
    if part in ("feet", "toes", "sole"):
        target = np.array(shift)
    if part in BODY_SHOTS:
        field, target = body_camera(rig, part)
    if field is None:
        raise ValueError(f"Unknown part {part}")
    camera.data.ortho_scale = field_mm / 1000 if field_mm else field
    R = mat(yaw, pitch)
    place(camera, target, R[2] * 1.2)
    if camera_key:
        R, reference, errors = registered_camera(
            scene, camera, part, camera_key, source, size
        )
        reference.save(out / (tag + "-reference.png"))
        options["calibration_px"] = max(errors)
    key = R.T @ mat(light, -rise)[:, 2]
    frame = R.T @ mat(-light * 0.82, -4)[:, 2]
    lamp(scene, "Key", target, key * 0.71, 0.45, 10.2, (1.0, 0.959, 0.913))
    lamp(scene, "Return", target, frame * 0.77, 0.79, 4.0, (0.79, 0.895, 1.0))
    lamp(
        scene,
        "Edge",
        target,
        R.T @ np.array([0.34, 0.29, -0.405]),
        0.39,
        11.0,
        (0.87, 0.916, 1.0),
    )
    lamp(scene, "Top", target, R.T @ np.array([-0.31, 0.54, -0.27]), 0.46, 4.2)
    output = out / (tag + ".png")
    scene.render.filepath = str(output)
    bpy.ops.render.render(write_still=True)
    secs = time.monotonic() - t
    write(
        out / (tag + ".json"),
        dict(
            options=options,
            elapsed=secs,
            source=digest(out / SUBJECT.blend),
            result=digest(output),
        ),
    )
    print("review", output, secs, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--tag", default="clay")
    for k, x in [
        ("yaw", 0.0),
        ("pitch", 0.0),
        ("light", -40.0),
        ("rise", 31.0),
        ("size", 620),
        ("samples", 12),
        ("level", 2),
        ("part", "head"),
        ("state", "rest"),
    ]:
        cli.add_argument("--" + k, type=type(x), default=x)
    cli.add_argument("--frame", type=int, default=1)
    cli.add_argument("--field-mm", type=float, default=0.0)
    cli.add_argument("--camera-key", default="")
    cli.add_argument("--source", default="vent9")
    run(**vars(cli.parse_args()))
