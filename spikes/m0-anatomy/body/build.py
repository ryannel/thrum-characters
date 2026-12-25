"""Install the paired controls as ordinary editable .blend files, offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from body.inputs import CANDIDATES, HEIGHT, OUT, Y_TO_Z, load, verify
from body.rig import bind, smooth
from body.motion import FRAME, FPS, LAST, matrices, position
from body.integrity import check, separate
from body.differential import EdgeResponse


def pack(src):
    # Keep aspect and seams intact. Reindex only occupied tiles into a square.
    tiles, ids = np.unique(np.floor(src.uv).astype(int), axis=0, return_inverse=True)
    ids = ids.ravel()
    f = np.cumsum([0] + [len(p) for p in src.polygons[:-1]])
    if np.any(np.minimum.reduceat(ids, f) != np.maximum.reduceat(ids, f)):
        raise ValueError(f"{src.name} source polygon crosses a tile")
    n = int(np.ceil(np.sqrt(len(tiles))))
    uv = (src.uv - tiles[ids] + np.column_stack((ids % n, ids // n))) / n
    if not ((uv >= 0.) & (uv <= 1.)).all():
        raise ValueError("UV outside atlas")
    return uv, dict(source_tiles=tiles.tolist(), grid=n, min=uv.min(0).tolist(), max=uv.max(0).tolist())


def scene(rig):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    s = bpy.context.scene
    s.render.fps = FPS
    s.frame_start, s.frame_end = 0, LAST
    s.unit_settings.system = "METRIC"
    for label, frame in FRAME.items():
        s.timeline_markers.new(label, frame=frame)

    arm = bpy.data.objects.new("Deform", bpy.data.armatures.new("Deform"))
    s.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for name in rig.names:
        bone = arm.data.edit_bones.new(name)
        bone.head = Y_TO_Z @ rig.j[name]
        bone.tail = Y_TO_Z @ rig.tails[name]
        if rig.parents[name]:
            bone.parent = arm.data.edit_bones[rig.parents[name]]
        bone.use_connect = False
        bone.use_deform = True
        bone.bbone_segments = 1
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.data.display_type = "STICK"
    mesh = bpy.data.meshes.new("Body")
    mesh.from_pydata((rig.source.v @ Y_TO_Z.T).tolist(), [], rig.source.polygons, shade_flat=False)
    mesh.update()
    uv, info = pack(rig.source)
    layer = mesh.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", uv.astype(np.float32).ravel())
    body = bpy.data.objects.new("Body", mesh)
    s.collection.objects.link(body)
    body.parent = arm
    for i, name in enumerate(rig.names):
        group = body.vertex_groups.new(name=name)
        for k in np.flatnonzero(rig.weights[:, i]):
            group.add([int(k)], float(rig.weights[k, i]), "REPLACE")
    skin = body.modifiers.new("Deform", "ARMATURE")
    skin.object = arm
    skin.use_deform_preserve_volume = False
    arm["study"] = "M0-B / " + rig.source.name
    arm["bind_frame"] = 0
    body["skin"] = "Linear blend, four influences, analytical inverse-skin residuals"
    return arm, body, info


def action(target, label):
    animation = target.animation_data_create()
    track = bpy.data.actions.new(label)
    slot = track.slots.new(target.id_type, target.name)
    strip = track.layers.new(label).strips.new(type="KEYFRAME")
    bag = strip.channelbags.new(slot)
    animation.action = track
    animation.action_slot = slot
    return bag


def fcurve(bag, path, values, index=0):
    curve = bag.fcurves.new(data_path=path, index=index)
    n = len(values)
    keys = curve.keyframe_points
    keys.add(n)
    keys.foreach_set("co", np.column_stack((np.arange(n), values)).astype(np.float32).ravel())
    linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    keys.foreach_set("interpolation", np.full(n, linear, dtype=np.int32))
    curve.update()


def skeleton_action(arm, rig):
    transforms = np.tile(np.eye(4), (LAST + 1, len(rig.names), 1, 1))
    for label, start in FRAME.items():
        for k in range(FPS + 1):
            transforms[start + k, :, :3] = matrices(rig, label, k / FPS)
    axis = np.eye(4)
    axis[:3, :3] = Y_TO_Z
    converted = axis @ transforms @ axis.T
    bag = action(arm, "Body test")
    for i, name in enumerate(rig.names):
        base = np.asarray(arm.data.bones[name].matrix_local)
        parent = rig.parents[name]
        relative = converted[:, i]
        if parent:
            relative = np.linalg.inv(converted[:, rig.index(parent)]) @ relative
        basis = np.linalg.inv(base) @ relative @ base
        quaternion = Rotation.from_matrix(basis[:, :3, :3]).as_quat(scalar_first=True)
        signs = np.where((quaternion[1:] * quaternion[:-1]).sum(1) < 0, -1, 1)
        quaternion[1:] *= np.cumprod(signs)[:, None]
        pb = arm.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        for c in range(4):
            fcurve(bag, pb.path_from_id("rotation_quaternion"), quaternion[:, c], c)
        if parent is None:
            for c in range(3):
                fcurve(bag, pb.path_from_id("location"), basis[:, c, 3], c)
        elif np.abs(basis[:, :3, 3]).max() > 2.e-6:
            raise ValueError(f"{name} detached from parent")
    return transforms[:, :, :3]


def support(rig, solver, pose):
    # The proof stool follows the individual's leg length. Height places the
    # seat 6–7 mm above the initial free skin surface at the same hip pose.
    v = solver.deformed(pose)
    z = position(rig, pose, "Hips")[2] + .01 * rig.h
    width, depth = .148 * rig.h, .102 * rig.h
    visible = (np.abs(v[:, 0]) < width) & (np.abs(v[:, 2] - z) < depth)
    height = float(v[visible, 1].min()) + .004 * rig.h
    return dict(z=float(z), height=height, half_width=width, half_depth=depth)


def compression(v, seat):
    # Tangential coordinates remain free. The narrow C1 strip rounds the stool rim.
    h, z = seat["height"], seat["z"]
    dx = np.abs(v[:, 0]) - seat["half_width"]
    dz = np.abs(v[:, 2] - z) - seat["half_depth"]
    inside = smooth(.026, .001, np.maximum(dx, dz))
    d = h + .00008 - v[:, 1]
    return inside * np.where(d < -.002, 0., np.where(d > .002, d, (d + .002) ** 2 / .008))


def response(body, rig, poses):
    solver = EdgeResponse(rig)
    seat = support(rig, solver, poses[FRAME["rise"]])
    body.shape_key_add(name="Basis", from_mix=False)
    bag = action(body.data.shape_keys, "Body response")
    keys = []
    peak = 0.
    for label, start in FRAME.items():
        samples = set(range(0, FPS + 1, 6))
        # Sample support every 60 Hz tick while contact is possible. Sparse
        # interpolation alone cut through the plate at the impact transient.
        if label == "rise":
            samples.update(range(0, 19))
        if label == "sit":
            samples.update(range(42, 61))
        knots = sorted(samples)
        # Interpolate inverse-skin residuals, not deformed vertex positions.
        basis = CubicSpline(knots, np.eye(len(knots)))(np.arange(FPS + 1))
        if np.max(np.abs(basis)) >= 2.:
            raise ValueError(f"{label} would clip a corrective slider")
        for k, sample in enumerate(knots):
            predicted, delta, linear = solver.evaluate(poses[start + sample])
            if label in ("rise", "sit"):
                shift = compression(predicted + delta, seat)
                delta[:, 1] += shift
                peak = max(peak, float(shift.max()))
            inverse = np.linalg.solve(linear, delta[..., None]).squeeze(-1)
            p = (rig.source.v + inverse) @ Y_TO_Z.T
            key = body.shape_key_add(name=f"{label}_{sample:02d}", from_mix=False)
            # At the dense-to-sparse boundary the cubic basis has negative
            # weights and a peak of 1.865. Clamping loses partition of unity.
            key.slider_min, key.slider_max = -2., 2.
            key.data.foreach_set("co", p.astype(np.float32).ravel())
            values = np.zeros(LAST + 1)
            values[start:start + FPS + 1] = basis[:, k]
            fcurve(bag, key.path_from_id("value"), values)
            keys.append(key.name)
    return dict(stool=seat, max_support_displacement_mm=peak * 1000., keys=keys)


def build(candidate, build):
    start = time.monotonic()
    source = load(candidate, build)
    clearance = separate(source)
    integrity = check(source)
    rig = bind(source)
    arm, body, atlas = scene(rig)
    poses = skeleton_action(arm, rig)
    response_data = response(body, rig, poses)
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()
    target = OUT / (source.name + ".blend")
    if len(bpy.data.texts) or any(b.bbone_segments != 1 for b in arm.data.bones):
        raise ValueError("Unexpected script or bendy bone")
    if any(n.startswith(("ORG-", "MCH-")) for n in rig.names):
        raise ValueError("Unexpected authoring bone")
    bpy.ops.wm.save_as_mainfile(filepath=str(target), compress=True, check_existing=False)
    manifest = dict(name=source.name, height=source.h, settings=source.settings, vertices=len(source.v),
                    polygons=len(source.polygons), quads=sum(len(p) == 4 for p in source.polygons),
                    triangles=sum(len(p) == 3 for p in source.polygons),
                    UV=atlas, parents=rig.parents, clearance=clearance, integrity=integrity,
                    frames=FRAME, fps=FPS, response=response_data,
                    max_weights=int(np.count_nonzero(rig.weights, axis=1).max()))
    (OUT / f"{source.name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(source.name, f"{time.monotonic()-start:.1f} s", len(response_data["keys"]), "keys",
          f"{target.stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidate", choices=CANDIDATES, nargs="+", default=CANDIDATES)
    cli.add_argument("--build", choices=HEIGHT, nargs="+", default=HEIGHT)
    args = cli.parse_args()
    verify()
    for c in args.candidate:
        for b in args.build:
            build(c, b)
