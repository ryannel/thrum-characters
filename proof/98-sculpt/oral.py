"""Adapt two dental arches, gingiva, independent jaw and tongue to the fitted face."""

import argparse, time, shutil
import numpy as np
from target import HOME, write, digest
from controls import bank
from harness.dental import (
    arches,
    blade,
    tongue_keys,
    local_frame,
    review,
    SWING,
    GLIDE,
    HINGE,
    SIDE,
    FORWARD,
)
from master import axes, material, reshape, set_deltas, select
import bpy
from mathutils import Vector


def inside(
    source,
    out,
    depth=12.4,
    root=0.42,
    backset=28.0,
    width=0.702,
    level=1.0,
    thickness=0.57,
):
    if out == source:
        raise ValueError("Keep the control files")
    out.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    arrays = {}
    bank("Tongue")
    native = np.load(HOME / "lenses/controls.npz")["Tongue__base"]
    with np.load(source / "level0.npz") as data:
        v, q = data["v"], data["q"]
    shapes = dict(np.load(source / "face.npz"))
    frame = local_frame(v, q)
    origin, R, scale = frame
    fit, parts = arches(HOME / "lenses", depth, root=root)
    parts["Tongue"] = blade(native, width, level, backset, thickness)
    keys = tongue_keys(parts["Tongue"]["p"])
    poses = [(round(float(a), 3), 0.0, 0.0, 0.0) for a in np.linspace(0, 1, 11)]
    poses.extend([(0.0, 1.0, 0.0, 0.0), (0.0, -1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)])
    poses.extend([(0.68, 0.0, 0.0, round(float(a), 3)) for a in np.linspace(0, 1, 12)])
    rec = review(v, q, shapes, frame, parts, keys, poses)
    for k, item in rec.items():
        if item:
            print(k, item, flush=True)
    for name, piece in parts.items():
        prefix = name + "__"
        arrays[prefix + "base"] = origin + scale * piece["p"] @ R
        if name == "Tongue":
            for k, move in keys.items():
                arrays[prefix + k] = scale * move @ R
        else:
            for k in ("low", "q", "uv"):
                arrays[prefix + k] = piece[k]
    arrays.update(
        pivot=origin + scale * HINGE @ R,
        basis=R,
        scale=np.array(scale),
        angle=np.array(SWING),
        glide=scale * np.stack([GLIDE, SIDE, SIDE * [-1.0, 1.0, 1.0], FORWARD]) @ R,
    )
    np.savez_compressed(out / "oral.npz", **arrays)
    parents = {}
    for name in (
        "face.npz",
        "joints.npz",
        "blink.npz",
        "level0.npz",
        "level1.npz",
        "level2.npz",
    ):
        shutil.copyfile(source / name, out / name)
        parents[name] = digest(source / name)
    write(
        out / "oral.json",
        dict(
            parents=parents,
            sha256=digest(out / "oral.npz"),
            origin=origin.tolist(),
            scale=float(scale),
            depth=depth,
            backset=backset,
            width=width,
            root=root,
            level=level,
            thickness=thickness,
            contacts=rec,
            seconds=round(time.monotonic() - t, 3),
        ),
    )
    print(
        "contact-free poses",
        sum(not x for x in rec.values()),
        "/",
        len(poses),
        "seconds",
        time.monotonic() - t,
        flush=True,
    )


def drive(body, channel, weights, dests):
    d = channel.driver
    d.type = "SCRIPTED"
    terms = []
    for i, (name, w) in enumerate(zip(dests, weights)):
        if abs(w) < 1.0e-10:
            continue
        var = d.variables.new()
        var.name = f"a{i}"
        var.type = "SINGLE_PROP"
        target = var.targets[0]
        target.id_type = "KEY"
        target.id = body.data.shape_keys
        target.data_path = f'key_blocks["{name}"].value'
        terms.append(f"({float(w):.10f})*{var.name}")
    d.expression = "+".join(terms) or "0."
    return d


def jaw_bone(rig, body, study, shift):
    pivot = study["pivot"] + shift
    B = study["basis"]
    select(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    jaw = rig.data.edit_bones.new("Jaw")
    jaw.parent = rig.data.edit_bones["Head"]
    jaw.head = axes(pivot)
    jaw.tail = axes(pivot + B[2] * 0.058)
    jaw.align_roll(Vector(axes(-B[1])))
    bpy.ops.object.mode_set(mode="OBJECT")
    R = np.array(rig.data.bones["Jaw"].matrix_local.to_3x3())
    if np.linalg.norm(R[:, 0] - axes(B[0])) > 1.0e-5:
        raise ValueError("Hinge roll")
    control = rig.pose.bones["Jaw"]
    control.rotation_mode = "XYZ"
    drive(
        body,
        control.driver_add("rotation_euler", 0),
        [float(study["angle"])],
        ["jawOpen"],
    )
    travel = axes(study["glide"]) @ R
    for i in range(3):
        drive(
            body,
            control.driver_add("location", i),
            travel[:, i],
            ["jawOpen", "jawLeft", "jawRight", "jawForward"],
        )
    bpy.context.view_layer.update()


def install(rig, body, study, shift):
    jaw_bone(rig, body, study, shift)
    tongue = bpy.data.objects["Tongue"]
    v = study["Tongue__base"] + shift
    reshape(tongue, v, np.eye(3))
    set_deltas(tongue, v, study, "Tongue__")
    dental = bpy.data.objects["Teeth"]
    # One object, two independent rigid groups, material boundary between crown and gum.
    p = np.vstack([study[name + "__base"] for name in ("Teeth", "Gingiva")]) + shift
    n = len(study["Teeth__base"])
    faces = np.vstack([study["Teeth__q"], study["Gingiva__q"] + n])
    region = np.arange(len(faces)) >= len(study["Teeth__q"])
    lower = np.r_[study["Teeth__low"], study["Gingiva__low"]]
    if np.any(np.ptp(lower[faces].astype(int), axis=1)):
        raise ValueError("Hinge split")
    mesh = bpy.data.meshes.new("Dental arches")
    mesh.from_pydata(axes(p).tolist(), [], faces.tolist())
    mesh.materials.append(bpy.data.materials["Teeth"])
    mesh.materials.append(
        material(bpy.data.materials.new("Gingiva"), (0.372, 0.317, 0.286))
    )
    mesh.polygons.foreach_set("material_index", region.astype("i"))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    uv = mesh.uv_layers.new(name="Dental UV")
    tex = np.vstack([study["Teeth__uv"], study["Gingiva__uv"]])
    uv.data.foreach_set("uv", np.ascontiguousarray(tex[faces], "f").ravel())
    mesh.update()
    dental.data = mesh
    for name, ids in (("Jaw", lower), ("Head", ~lower)):
        group = dental.vertex_groups.get(name) or dental.vertex_groups.new(name=name)
        group.add(np.flatnonzero(ids).tolist(), 1.0, "REPLACE")
    dental["arch"] = "Parametric, inferred on a closed mouth"
    dental["crowns"] = 28


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", required=True)
    cli.add_argument("--label", required=True)
    cli.add_argument("--depth", type=float, default=12.4)
    cli.add_argument("--root", type=float, default=0.42)
    cli.add_argument("--width", type=float, default=0.702)
    cli.add_argument("--level", type=float, default=1.0)
    cli.add_argument("--thickness", type=float, default=0.57)
    cli.add_argument("--backset", type=float, default=28.0)
    args = vars(cli.parse_args())
    source = HOME / args.pop("source")
    out = HOME / args.pop("label")
    inside(source, out, **args)
