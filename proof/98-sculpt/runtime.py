"""Evaluate the saved sculpt to a separate skinned, morphable glTF runtime copy."""

import argparse
import time
import json
import struct
from target import SUBJECT, HOME, write, digest
from inspect_master import open_file
from multires import array, get_mesh, select
from reach import END, FPS
import bpy
import numpy as np


def capture(objects):
    values = {
        o.name: np.empty((END, len(o.data.shape_keys.key_blocks))) for o in objects
    }
    for frame in range(1, END + 1):
        bpy.context.scene.frame_set(frame)
        for o in objects:
            values[o.name][frame - 1] = [k.value for k in o.data.shape_keys.key_blocks]
    bpy.context.scene.frame_set(1)
    return values


def freeze(o, values, transfer=None):
    keys = o.data.shape_keys
    names = [k.name for k in keys.key_blocks]
    keys.animation_data_clear()
    for k in keys.key_blocks:
        k.value = 0.0
    if o.name == "Master":
        for modifier in o.modifiers:
            if modifier.type == "ARMATURE":
                modifier.show_viewport = False
        graph = bpy.context.evaluated_depsgraph_get()
        raw = get_mesh(o)
        base = array(raw)
        if transfer and np.max(np.abs(transfer["ref"] - base)) > 5.0e-6:
            raise ValueError("Changed rest shape during export")
        shapes = {}
        for i, k in enumerate(keys.key_blocks):
            if not i:
                continue
            k.value = 1.0
            graph.update()
            current = o.evaluated_get(graph).data
            delta = array(current) - base
            if len(delta) != len(base):
                raise ValueError("Topology changed")
            if transfer and k.name in transfer["changes"]:
                delta += transfer["changes"][k.name]
            delta[np.max(abs(delta), axis=1) < 4.0e-7] = 0.0
            shapes[k.name] = np.ascontiguousarray(base + delta, dtype="f")
            k.value = 0.0
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                m.show_viewport = True
                m.use_deform_preserve_volume = False
            else:
                o.modifiers.remove(m)
        o.data = raw
        if transfer:
            from surface_bind import mount

            mount(o, transfer["names"], transfer["weights"])
        o.shape_key_add(name=names[0])
        for name, p in shapes.items():
            k = o.shape_key_add(name=name, from_mix=False)
            k.data.foreach_set("co", p.ravel())
            k.value = 0.0
        select(o)
        bpy.ops.object.vertex_group_limit_total(
            group_select_mode="BONE_DEFORM", limit=4
        )
        bpy.ops.object.vertex_group_normalize_all(
            group_select_mode="BONE_DEFORM", lock_active=False
        )
        keys = o.data.shape_keys
    active = {}
    for i, k in enumerate(keys.key_blocks):
        k.value = 0.0
        if not i or abs(values[:, i]).max() < 1.0e-6:
            continue
        k.slider_max = max(k.slider_max, float(values[:, i].max()))
        for frame, value in enumerate(values[:, i], 1):
            k.value = float(value)
            k.keyframe_insert("value", frame=frame, group="Runtime")
        active[k.name] = round(float(values[:, i].max()), 5)
    print(
        o.name, len(o.data.vertices), len(names) - 1, "moving", len(active), flush=True
    )
    return dict(vertices=len(o.data.vertices), morphs=names[1:], active=active)


def metadata(p):
    with p.open("rb") as f:
        header = f.read(20)
        if header[:4] != b"glTF" or header[16:20] != b"JSON":
            raise ValueError(p)
        return json.loads(f.read(struct.unpack("<I", header[12:16])[0]))


def union_take(path):
    """Blender scene export may separate the rig and driven expression channels."""
    raw = bytearray(path.read_bytes())
    doc = metadata(path)
    offset = 20 + struct.unpack_from("<I", raw, 12)[0]
    if raw[offset + 4 : offset + 8] != b"BIN\0":
        raise ValueError("Missing GLB body")
    track = dict(name="Reach and bend", samplers=[], channels=[])
    targets = set()
    times = set()
    for anim in doc["animations"]:
        base = len(track["samplers"])
        track["samplers"].extend(anim["samplers"])
        times.update(row["input"] for row in anim["samplers"])
        for c in anim["channels"]:
            key = tuple(c["target"][name] for name in ("node", "path"))
            if key in targets:
                raise ValueError("Two channels control the same property")
            track["channels"].append(dict(c, sampler=c["sampler"] + base))
            targets.add(key)
    start = min(doc["accessors"][k]["min"][0] for k in times)
    end = max(doc["accessors"][k]["max"][0] for k in times)
    if abs(end - start - (END - 1) / FPS) > 1.0e-4:
        raise ValueError("Incorrect take length")
    starts = set()
    for k in times:
        a = doc["accessors"][k]
        view = doc["bufferViews"][a["bufferView"]]
        if (
            a["componentType"] != 5126
            or a["type"] != "SCALAR"
            or view.get("byteStride", 4) != 4
        ):
            raise ValueError("Unexpected time encoding")
        p = offset + 8 + view.get("byteOffset", 0) + a.get("byteOffset", 0)
        data = np.frombuffer(raw, "<f4", count=a["count"], offset=p)
        if p not in starts:
            data[:] = np.maximum(0, data - start)
            starts.add(p)
        a.update(min=[float(data.min())], max=[float(data.max())])
    doc["animations"] = [track]
    doc["asset"]["copyright"] = (
        "Private fictional character study. Redistribution pending source clearance."
    )
    payload = json.dumps(doc, separators=(",", ":")).encode()
    payload += b" " * ((-len(payload)) % 4)
    chunk = raw[offset:]
    path.write_bytes(
        struct.pack(
            "<4sIII4s",
            b"glTF",
            2,
            20 + len(payload) + len(chunk),
            len(payload),
            b"JSON",
        )
        + payload
        + chunk
    )


def bake_jaw(rig):
    """Portable jaw channels from the master controls. Preserve the editable file."""
    jaw = rig.pose.bones.get("Jaw")
    if not jaw:
        return
    pose = []
    for frame in range(1, END + 1):
        bpy.context.scene.frame_set(frame)
        pose.append((jaw.location.copy(), jaw.rotation_euler.copy()))
    for i in range(3):
        jaw.driver_remove("location", i)
    jaw.driver_remove("rotation_euler", 0)
    for frame, (p, r) in enumerate(pose, 1):
        jaw.location = p
        jaw.rotation_euler = r
        jaw.keyframe_insert("location", frame=frame, group="Jaw")
        jaw.keyframe_insert("rotation_euler", frame=frame, group="Jaw")
    bpy.context.scene.frame_set(1)


def convert(folder, level, *, target=None, method="raw", radius=5.0):
    t = time.monotonic()
    body, rig = open_file(folder)
    body.modifiers["Sculpt detail"].levels = level
    transfer = None
    if method != "raw":
        from rig_shapes import prepare

        transfer = prepare(body, rig, method, radius)
    if target is not None:
        import shutil

        if folder == target:
            raise ValueError("Use a fresh export folder")
        target.mkdir(exist_ok=True, parents=True)
        for name in (SUBJECT.blend, "master.json"):
            shutil.copyfile(folder / name, target / name)
        folder = target
    objects = [body, bpy.data.objects["Tongue"], bpy.data.objects["Teeth"]]
    fixed = [o for o in objects if o.data.shape_keys is None]
    objects = [o for o in objects if o.data.shape_keys is not None]
    bake_jaw(rig)
    values = capture(objects)
    doc = {
        o.name: freeze(o, values[o.name], transfer if o == body else None)
        for o in objects
    }
    for o in fixed:
        doc[o.name] = dict(vertices=len(o.data.vertices), morphs=[], active={})
    bpy.context.scene.frame_set(1)
    for side in ("Left", "Right"):
        # Three.js and several engines deduplicate names globally, including joints.
        eye = bpy.data.objects["Eye" + side]
        eye.name = eye.data.name = "Globe" + side
    path = folder / SUBJECT.glb
    bpy.ops.export_scene.gltf(
        filepath=str(path),
        export_format="GLB",
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_animations=True,
        export_frame_range=True,
        export_armature_object_remove=True,
        export_animation_mode="SCENE",
        export_morph_animation=True,
        export_try_sparse_sk=True,
        export_try_omit_sparse_sk=True,
        export_morph_normal=True,
        export_morph_tangent=False,
        export_extras=False,
    )
    union_take(path)
    doc2 = metadata(path)
    clips = [
        dict(
            name=a.get("name"),
            targets=len(a["channels"]),
            paths=sorted(set(r["target"]["path"] for r in a["channels"])),
        )
        for a in doc2.get("animations", [])
    ]
    print(clips)
    if (
        not clips
        or not any("weights" in a["paths"] for a in clips)
        or not any("rotation" in a["paths"] for a in clips)
    ):
        raise ValueError("Incomplete animation")
    count = max(len(s["joints"]) for s in doc2["skins"])
    if count < 54 + int("Jaw" in rig.pose.bones):
        raise ValueError(f"Only {count} bones")
    report = dict(
        meshes=doc,
        skin=transfer["report"] if transfer else dict(method="raw"),
        frames=END,
        fps=FPS,
        level=level,
        clips=clips,
        bones=count,
        source=digest(folder / SUBJECT.blend),
        sha256=digest(path),
        bytes=path.stat().st_size,
        seconds=round(time.monotonic() - t, 3),
    )
    write(folder / "runtime.json", report)
    print("exported", path, report["bytes"], report["seconds"], "s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", default="joints2")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--target")
    cli.add_argument(
        "--method", choices=("raw", "rest", "single", "arcs"), default="raw"
    )
    cli.add_argument("--radius", type=float, default=5.0)
    args = cli.parse_args()
    convert(
        HOME / args.label,
        args.level,
        target=HOME / args.target if args.target else None,
        method=args.method,
        radius=args.radius,
    )
