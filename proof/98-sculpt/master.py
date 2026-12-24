"""Assemble an editable, full-body Blender multires maquette and test it after reload."""

import os
import argparse
import time
import numpy as np
from target import SUBJECT, HOME, ROOT, read, write, digest

os.environ.setdefault("BLENDER_USER_RESOURCES", str(ROOT / ".cache/blender-user"))
import bpy
from mathutils import Matrix, Vector
from base import T
from base import attached
from harness.space import BODY
from conform import LID, mirror
from bind import load
from multires import attach, select, array, get_mesh
from reach import performance, FPS, END

AXES = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])


def axes(v):
    return np.asarray(v) @ AXES.T


def reset_scene():
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.open_mainfile(filepath=str(T / "master.blend"), load_ui=True)
    for o in bpy.data.objects:
        if o.type == "MESH" and o.data.shape_keys:
            for k in o.data.shape_keys.key_blocks:
                k.value = 0.0
            o.active_shape_key_index = 0
            o.show_only_shape_key = False
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = END
    scene.render.fps = FPS
    scene.unit_settings.system = "METRIC"
    scene.frame_set(1)
    return bpy.data.objects["Master"], bpy.data.objects["Deformation"]


def write_coords(attr, p):
    attr.foreach_set("co", np.ascontiguousarray(p, dtype="f").ravel())


def reshape(o, vertices, rot, transport=None):
    if len(vertices) != len(o.data.vertices):
        raise ValueError(f"{o.name} topology")
    p = axes(vertices)
    keys = o.data.shape_keys.key_blocks
    full = np.empty((len(p), 3), "f")
    initial = full.copy()
    keys[0].data.foreach_get("co", initial.ravel())
    for k in keys[1:]:
        k.data.foreach_get("co", full.ravel())
        d = (full - initial) @ AXES @ rot.T
        if transport is not None:
            d = transport(d)
        write_coords(k.data, p + axes(d))
        k.value = 0.0
    write_coords(keys[0].data, p)
    write_coords(o.data.vertices, p)
    o.data.update()


def set_deltas(obj, base, bank, prefix=""):
    keys = obj.data.shape_keys.key_blocks
    expected = {prefix + k.name for k in keys[1:]}
    available = {
        k for k in bank.files if k.startswith(prefix) and not k.endswith("__base")
    }
    if expected != available:
        raise ValueError(f"{obj.name} control mismatch {expected ^ available}")
    for key in keys[1:]:
        data = bank[prefix + key.name]
        if data.shape != base.shape or not np.isfinite(data).all():
            raise ValueError("Invalid shape " + key.name)
        write_coords(key.data, axes(base + data))
    obj.data.update()


def adjust_bones(rig, bones, rotations):
    select(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    for bone in rig.data.edit_bones:
        k = bone.name
        a, b = axes(bones[k])
        if np.linalg.norm(a - b) < 0.0001:
            raise ValueError("Short bone " + k)
        axis = Vector(AXES @ rotations[k] @ AXES.T @ np.array(bone.z_axis))
        bone.head = a
        bone.tail = b
        bone.align_roll(axis)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()


def material(m, color, roughness=0.56):
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    p = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = (*color, 1.0)
    p.inputs["Roughness"].default_value = roughness
    return m


def eyes(body, v, bones, custom=None):
    material(bpy.data.materials["Globe"], (0.55, 0.53, 0.49), 0.42)
    outer = material(bpy.data.materials.new("Iris relief"), (0.21, 0.23, 0.22))
    pupil = material(bpy.data.materials.new("Pupil relief"), (0.055, 0.058, 0.054))
    for sign, side in [(1, "Left"), (-1, "Right")]:
        key = "Eye" + side
        eye = bpy.data.objects[key]
        lids = LID if sign > 0 else mirror()[LID]
        radius = np.array([0.0156, 0.0133, 0.0129])
        center = 0.5 * (v[lids[0]] + v[lids[15]])
        center[2] = v[lids[0], 2] - 0.0011 - radius[2]
        if custom is not None:
            center, radius = custom[side]
        bones[key] = np.stack([center, center + [0, 0, radius[2]]])
        eye.location = axes(center)
        if custom is not None:
            from harness.optics import shell

            vertices, triangles, materials = shell(radius)
            mesh = bpy.data.meshes.new("Globe" + side)
            mesh.from_pydata(axes(vertices).tolist(), [], triangles.tolist())
            mesh.update()
            for mat in (bpy.data.materials["Globe"], outer, pupil):
                mesh.materials.append(mat)
            mesh.polygons.foreach_set("material_index", materials.astype("i"))
            mesh.polygons.foreach_set("use_smooth", np.ones(len(triangles), bool))
            eye.data = mesh
            group = eye.vertex_groups.get(key) or eye.vertex_groups.new(name=key)
            group.add(list(range(len(vertices))), 1.0, "REPLACE")
            continue
        unit = array(eye.data)
        unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
        eye.data.materials.append(outer)
        eye.data.materials.append(pupil)
        g = (unit @ AXES) * radius
        # The matte study uses a shallow iris and a recessed pupil in place of textures.
        d = np.linalg.norm(g[:, :2], axis=1)
        g[:, 2] -= (g[:, 2] > 0) * np.exp(-((d / 0.00235) ** 2)) * 0.0005
        write_coords(eye.data.vertices, axes(g))
        eye.data.update()
        for face in eye.data.polygons:
            p = np.array(face.center) @ AXES
            r = np.linalg.norm(p[:2])
            face.material_index = (
                0 if p[2] <= 0 or r > 0.0058 else (2 if r < 0.0026 else 1)
            )
        eye.data.update()


def action(rig, body, joints):

    select(rig)
    bases = {b.name: np.array(b.matrix_local.to_3x3()) for b in rig.data.bones}
    p = {k: pair[0] for k, pair in joints.items()}
    keys = body.data.shape_keys
    previous = {}
    for frame in range(1, END + 1):
        shift, rot, face = performance(p, (frame - 1) / FPS)
        hip = rig.pose.bones["Hips"]
        hip.location = bases["Hips"].T @ AXES @ shift
        hip.keyframe_insert("location", frame=frame, group="Hips")
        for k, r in rot.items():
            B = bases[k]
            bone = rig.pose.bones[k]
            bone.rotation_mode = "QUATERNION"
            q = Matrix(B.T @ AXES @ r.as_matrix() @ AXES.T @ B).to_quaternion()
            if k in previous:
                q.make_compatible(previous[k])
            previous[k] = q
            bone.rotation_quaternion = q
            bone.keyframe_insert("rotation_quaternion", frame=frame, group=k)
        for k, value in face.items():
            key = keys.key_blocks[k]
            key.value = float(value)
            key.keyframe_insert("value", frame=frame, group="Expression")
    rig.animation_data.action.name = f"{SUBJECT.stem} - Reach and bend"
    keys.animation_data.action.name = f"{SUBJECT.stem} - Look and blink"
    bpy.context.scene.frame_set(1)


def stage(body, rig, source):
    select(body)
    bpy.context.scene.frame_set(1)
    rig.show_in_front = False
    body["study"] = f"{SUBJECT.stem} · local development only"
    body["capture digest"] = source
    body["status"] = "Fictional R&D sculpt. See proof/98-sculpt for source terms."
    body["base licence"] = "CC0 HM08 geometry"
    if "license" in body:
        del body["license"]
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active
            view.region_3d.view_distance = 2.84
            view.region_3d.view_location = (0.0, -0.032, 0.86)
            view.region_3d.view_perspective = "ORTHO"
            view.region_3d.view_rotation = (0.69636, 0.69636, 0.12279, 0.12279)
            view.overlay.show_overlays = False
            view.shading.type = "SOLID"
            view.shading.light = "STUDIO"
            view.shading.color_type = "MATERIAL"
            view.shading.show_cavity = True
    txt = bpy.data.texts.get("Read me") or bpy.data.texts.new("Read me")
    txt.clear()
    txt.write(
        f"{SUBJECT.stem}     ·     98\n\nPrivate development master derived from ten selected views. See proof/98-sculpt.\n\nFrame 1 is the open bind. Play 1–145 to test the rig. The Deformation armature and 52 Master face controls remain editable. Teeth and Tongue follow Master.\n\nThe base cage is the CC0 HM08 topology. The complete asset and study inputs are not cleared for release.\n"
    )


def reskin(body, space, v, q, amount, planted=False, reduction="hard"):
    from harness.contact import smooth_skin

    if not amount and not planted:
        return space.skin
    weights = (
        smooth_skin(
            v, q, space.skin, space.bones[:-2], amount * 0.001, reduction=reduction
        )
        if amount
        else space.skin
    )
    if planted:
        from harness.pads import plant_skin

        weights = plant_skin(v, weights, space.bones[:-2])
    indices = list(range(len(v)))
    for i, name in enumerate(space.bones[:-2]):
        group = body.vertex_groups.get(name) or body.vertex_groups.new(name=name)
        group.remove(indices)
        for t in np.flatnonzero(weights[:, i] > 0):
            group.add([int(t)], float(weights[t, i]), "REPLACE")

    return weights


def correct(
    body, rig, v, q, bones, space, w, radius, strain=0.0, sample=1, planted=False
):
    from harness.correctives import generate

    if strain:
        from sample_skin import skin_sample

        mounted = skin_sample(body, v, q, space, AXES, sample)
    report = {}
    if planted:
        from harness.pads import corrective_envelope

        taper = corrective_envelope(v, bones)
    for target in generate(v, q, bones, space, w, radius * 0.001):
        if strain:
            target.changes, report[target.name] = mounted.solve(target, bones, strain)
            print("joint", target.name, report[target.name], flush=True)
        if planted:
            target.changes *= taper[:, None]
        key = body.shape_key_add(name=target.name, from_mix=False)
        write_coords(key.data, axes(v + target.changes))
        key.slider_max = 1.3
        key.value = 0.0
        driver = key.driver_add("value").driver
        driver.type = "SCRIPTED"
        R = np.array(rig.data.bones[target.joint].matrix_local.to_3x3())
        axis = R.T @ AXES @ target.axis
        for axis_name in "xyz":
            var = driver.variables.new()
            var.type = "TRANSFORMS"
            var.name = "q" + axis_name
            ref = var.targets[0]
            ref.id = rig
            ref.bone_target = target.joint
            ref.transform_space = "LOCAL_SPACE"
            ref.transform_type = "ROT_" + axis_name.upper()
            ref.rotation_mode = "QUATERNION"
        dot = "+".join(f"({a:.8f})*q{k}" for a, k in zip(axis, "xyz"))
        driver.expression = f"min(1.18,max(0,{dot}))"
        print(
            target.name,
            "contacts",
            target.contacts,
            "peak mm",
            round(np.linalg.norm(target.changes, axis=1).max() * 1000, 3),
        )

    return report


def build(
    label="block",
    levels=2,
    source=None,
    sigma=0.0,
    dual=False,
    correctives=0.0,
    strain=0.0,
    sample=1,
    clearance=False,
    reduction="hard",
):
    if strain and (sample > levels or not correctives or dual):
        raise ValueError(
            "Stretch fitting needs a sampled subdivision and linear skinning with correctives"
        )
    started = time.monotonic()
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    src = read(HOME / "lock.json")["fingerprint"]
    fit, x = load()
    st = fit.stance(x)
    _, bones = st.single()
    transforms = st.matrices()
    rot, t = transforms["Head"]
    folder = HOME / source if source else HOME / "layers/maps"
    if (folder / "joints.npz").is_file():
        with np.load(folder / "joints.npz") as tuned:
            if set(tuned.files) != set(bones):
                raise ValueError("Incomplete rest skeleton")
            bones = {k: tuned[k] for k in bones}
    layers = [np.load(folder / f"level{i}.npz") for i in range(1, levels + 1)]
    data = np.load(folder / "level0.npz" if source else HOME / "safe/maps.npz")
    v, q = data["v"], data["q"]
    floor = float(data["ground"]) if "ground" in data else float(v[:, 1].min())
    shift = np.array([0.0, -floor, 0.0])
    v = v + shift
    layers = [dict(q=layer["q"], v=layer["v"] + shift) for layer in layers]
    bones = {k: ab + shift for k, ab in bones.items()}
    body, rig = reset_scene()
    material(bpy.data.materials["Clay"], (0.51, 0.481, 0.434))
    material(bpy.data.materials["Teeth"], (0.66, 0.62, 0.56))
    material(bpy.data.materials["Tongue"], (0.34, 0.31, 0.29))
    reshape(body, v, rot)
    if (folder / "face.npz").is_file():
        with np.load(folder / "face.npz") as bank:
            set_deltas(body, v, bank)
    weights = reskin(
        body, fit.space, v, q, sigma, planted="ground" in data, reduction=reduction
    )
    body.modifiers["Deformation"].use_deform_preserve_volume = dual
    rest = st.space.geometry(st.mix[0, 2:])
    has_jaw = (folder / "oral.npz").is_file()
    if not has_jaw:
        for name, key in (("Teeth", "teeth/teeth_base"), ("Tongue", "tongue/tongue01")):
            verts = (attached(key, rest * 10) * 0.1) @ rot.T + t + shift
            reshape(bpy.data.objects[name], verts, rot)
    custom = None
    if (folder / "blink.npz").is_file():
        with np.load(folder / "blink.npz") as optics:
            custom = {
                side: (optics[side][0] + shift, optics[side][1])
                for side in ("Left", "Right")
            }
    eyes(body, v, bones, custom)
    adjust_bones(rig, bones, {k: z[0] for k, z in transforms.items()})
    if has_jaw:
        from oral import install

        with np.load(folder / "oral.npz") as oral:
            install(rig, body, oral, shift)
    result = attach(body, v, q, layers, axes)
    if correctives:
        improvements = correct(
            body,
            rig,
            v,
            q,
            bones,
            fit.space,
            weights,
            correctives,
            strain,
            sample,
            planted="ground" in data,
        )
        if improvements:
            write(out / "strain.json", improvements)
    action(rig, body, bones)
    stage(body, rig, src)
    if clearance:
        from harness.clearance import chest

        clearances = chest(v, q)
        for c in clearances:
            k = body.shape_key_add(name=c.name, from_mix=False)
            write_coords(k.data, axes(v + c.change))
            k.slider_min = -float(c.bound)
            k.slider_max = float(c.bound)
            k.value = 0.0
        bpy.data.texts["Read me"].write(
            "\nChest contact mm.L and .R adjust local garment clearance. Zero preserves the fit. "
            "One unit adds one millimetre of centre-to-rim clearance on the unloaded limit surface. "
            "This is an editable allowance. Its value behind fabric is unknown. Check the drape after adjustment.\n"
        )
    path = out / SUBJECT.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path))
    body = bpy.data.objects["Master"]
    rig = bpy.data.objects["Deformation"]
    if (
        len(body.data.vertices) != BODY
        or len(body.data.shape_keys.key_blocks) < 53
        or len(rig.data.bones) != 54 + int(has_jaw)
    ):
        raise ValueError("Rig lost on reload")
    if clearance:
        for c in clearances:
            k = body.data.shape_keys.key_blocks[c.name]
            pts = np.empty_like(v, dtype="f")
            k.data.foreach_get("co", pts.ravel())
            if k.value or np.max(abs(pts @ AXES - v - c.change)) > 2e-7:
                raise ValueError("Check clothing adjustment after reload")
    mesh = get_mesh(body)
    actual = array(mesh) @ AXES
    if not np.isfinite(actual).all() or not 1.65 < np.ptp(actual[:, 1]) < 1.78:
        raise ValueError("Invalid scale on reload")
    print(
        "reload",
        len(actual),
        actual.min(0).round(5),
        actual.max(0).round(5),
        flush=True,
    )
    bpy.data.meshes.remove(mesh)
    write(
        out / "master.json",
        dict(
            source=src,
            sha256=digest(path),
            triangles=len(actual) * 2 - 4,
            multires=result,
            skin=dict(
                sigma_mm=sigma,
                reduction=reduction,
                dual=dual,
                strain=strain,
                sample=sample,
                radius_mm=correctives,
            ),
            seconds=round(time.monotonic() - started, 3),
        ),
    )
    print("saved", path, time.monotonic() - started)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", default="block")
    cli.add_argument("--levels", type=int, default=2)
    cli.add_argument("--source")
    cli.add_argument("--sigma", type=float, default=0.0)
    cli.add_argument("--dual", action="store_true")
    cli.add_argument("--correctives", type=float, default=0.0)
    cli.add_argument("--strain", type=float, default=0.0)
    cli.add_argument(
        "--reduction", choices=("hard", "falloff", "compact", "taper"), default="hard"
    )
    cli.add_argument("--clearance", action="store_true")
    cli.add_argument("--sample", choices=[1, 2], type=int, default=1)
    args = cli.parse_args()
    build(**vars(args))
