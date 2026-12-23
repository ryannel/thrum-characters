"""Blender guides plus a self-contained, animated card fallback in the actual body export."""

from fit import arguments
from rig import SPEECH, digest
from bind import Rig
import json, time, struct
import numpy as np
from hair_blender import bpy, attribute, blender_xyz
from take_export import publish


def guides(g, rig, body, readback):
    p = g["points"]
    dat = bpy.data.hair_curves.new("Groom Guides")
    dat.add_curves([p.shape[1]] * len(p))
    dat.set_types(type="POLY")
    xyz = blender_xyz(p * 0.001)
    dat.position_data.foreach_set("vector", np.ascontiguousarray(xyz, "f").ravel())
    dat.surface = body
    dat.surface_uv_map = body.data.uv_layers.active.name
    uv = readback.array(readback.attr["TEXCOORD_0"])[g["faces"]].copy()
    uv[..., 1] = 1 - uv[..., 1]
    roots = (uv * g["bary"][..., None]).sum(1)
    attribute(dat, "surface_uv_coordinate", "FLOAT2", "CURVE", roots)
    attribute(dat, "radius", "FLOAT", "POINT", np.full(p.shape[:2], 0.00016))
    attribute(dat, "guide_id", "INT", "CURVE", g["uid"])
    attribute(dat, "release_fraction", "FLOAT", "CURVE", g["release"])
    attribute(dat, "mobility", "FLOAT", "CURVE", g["soft"])
    attribute(dat, "root_weights", "FLOAT_VECTOR", "CURVE", g["bary"])
    for j in range(3):
        attribute(dat, "export_corner_" + str(j), "INT", "CURVE", g["faces"][:, j])
    ob = bpy.data.objects.new(dat.name, dat)
    bpy.context.collection.objects.link(ob)
    ob.parent = rig
    ob.parent_type = "BONE"
    ob.parent_bone = "Head"
    from mathutils import Matrix

    b = rig.data.bones["Head"]
    ob.matrix_parent_inverse = (
        rig.matrix_world @ b.matrix_local @ Matrix.Translation((0, b.length, 0))
    ).inverted()
    ob.hide_render = True
    ob.hide_set(True)
    ob["guideDonor"] = str(g["style"])
    return ob


def pigment(out):
    mat = bpy.data.materials.new("Groom | Fibre atlas")
    mat.use_nodes = True
    tree = mat.node_tree

    def node(t, x, y):
        ob = tree.nodes.new("ShaderNode" + t)
        ob.location = (x, y)
        return ob

    tex = node("TexImage", -925, 300)
    tex.image = bpy.data.images.load(str(out / "fibre.png"))
    tex.image.pack()
    bs = tree.nodes.get("Principled BSDF")
    bs.inputs["Roughness"].default_value = 0.515
    bs.inputs["Specular IOR Level"].default_value = 0.24
    bs.inputs["Anisotropic"].default_value = 0.70
    grain = node("TexImage", -925, -250)
    grain.image = bpy.data.images.load(str(out / "grain.png"))
    grain.image.colorspace_settings.name = "Non-Color"
    grain.image.pack()
    normal = node("NormalMap", -520, -300)
    tree.links.new(grain.outputs["Color"], normal.inputs["Color"])
    tree.links.new(normal.outputs["Normal"], bs.inputs["Normal"])
    tint = node("VertexColor", -910, 0)
    tint.layer_name = "Fibre tone"
    mult = node("MixRGB", -540, 360)
    mult.blend_type = "MULTIPLY"
    mult.inputs[0].default_value = 1
    tree.links.new(tex.outputs["Color"], mult.inputs[1])
    tree.links.new(tint.outputs["Color"], mult.inputs[2])
    tree.links.new(mult.outputs[0], bs.inputs["Base Color"])
    mask = node("Math", -480, -10)
    mask.operation = "GREATER_THAN"
    mask.inputs[1].default_value = 0.175
    tree.links.new(tex.outputs["Alpha"], mask.inputs[0])
    tree.links.new(mask.outputs[0], bs.inputs["Alpha"])
    mat.use_backface_culling = False
    return mat


def animate(keys, a):
    owner = keys.animation_data_create()
    for item in a:
        if not item.startswith("drive_"):
            continue
        label = item[6:]
        action = bpy.data.actions[label]
        slot = action.slots.new("KEY", keys.name)
        bag = action.layers[0].strips[0].channelbag(slot, ensure=True)
        for k, axis, sign in [
            ("SwayA", 0, 1),
            ("SwayB", 0, -1),
            ("LagA", 1, 1),
            ("LagB", 1, -1),
        ]:
            values = np.maximum(0, sign * a[item][:, axis])
            curve = bag.fcurves.new(
                data_path=keys.key_blocks[k].path_from_id("value"), index=0
            )
            curve.keyframe_points.add(len(values))
            curve.keyframe_points.foreach_set(
                "co", np.c_[np.arange(len(values)), values].astype("f").ravel()
            )
            for f in curve.keyframe_points:
                f.interpolation = "LINEAR"
            curve.update()
        if label == "Approach":
            owner.action = action
            owner.action_slot = slot
        else:
            tr = owner.nla_tracks.new()
            tr.name = label
            tr.mute = True
            strip = tr.strips.new(label, 0, action)
            strip.action_slot = slot


def attach(ob, rig, weights):
    ob.parent = rig
    mod = ob.modifiers.new("Bind to character", "ARMATURE")
    mod.object = rig
    for bone, values in weights.items():
        group = ob.vertex_groups.new(name=bone)
        values = np.round(values.ravel() * 4096).astype(int)
        order = np.argsort(values)
        unique, first = np.unique(values[order], return_index=True)
        for key, verts in zip(unique, np.split(order, first[1:])):
            if key:
                group.add(verts.tolist(), float(key) / 4096, "REPLACE")


def cards(a, out, rig):
    v = blender_xyz(a["pos"] * 0.001).reshape(-1, 3)
    f = a["faces"]
    mesh = bpy.data.meshes.new("Ribbons")
    mesh.from_pydata(v.tolist(), [], f.tolist())
    mesh.materials.append(pigment(out))
    uv = mesh.uv_layers.new(name="Atlas")
    uv.data.foreach_set("uv", a["uv"].reshape(-1, 2)[f].astype("f").ravel())
    color = mesh.color_attributes.new(
        name="Fibre tone", type="BYTE_COLOR", domain="POINT"
    )
    t = a["color"].ravel()
    color.data.foreach_set("color", np.c_[t, t, t, np.ones(len(v))].astype("f").ravel())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    mesh.update()
    mesh.normals_split_custom_set_from_vertices(
        blender_xyz(a["normal"]).reshape(-1, 3).tolist()
    )
    ob = bpy.data.objects.new("Locks", mesh)
    bpy.context.collection.objects.link(ob)
    ob.shape_key_add(name="Basis")
    for key in ["SwayA", "SwayB", "LagA", "LagB"]:
        k = ob.shape_key_add(name=key, from_mix=False)
        mapped = blender_xyz((a["pos"] + a[key]) * 0.001).astype("f")
        k.data.foreach_set("co", mapped.ravel())
    mesh.shape_keys.name = "Fibre motion"
    animate(mesh.shape_keys, a)
    attach(ob, rig, {k[5:]: v for k, v in a.items() if k.startswith("skin_")})
    return ob


def undercoat(folder, rig):
    a = dict(np.load(folder / "root.npz"))
    mesh = bpy.data.meshes.new("Root mesh")
    f = a["faces"]
    mesh.from_pydata(blender_xyz(a["v"] * 0.001).tolist(), [], f.tolist())
    mat = bpy.data.materials.new("Groom | Root shadow")
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    bs.inputs["Roughness"].default_value = 0.92
    bs.inputs["Specular IOR Level"].default_value = 0.08
    node = tree.nodes.new("ShaderNodeTexImage")
    node.location = (-420, 140)
    node.image = bpy.data.images.load(str(folder / "root.png"))
    node.image.pack()
    tree.links.new(node.outputs["Color"], bs.inputs["Base Color"])
    tree.links.new(node.outputs["Alpha"], bs.inputs["Alpha"])
    mat.surface_render_method = "BLENDED"
    mat.use_backface_culling = True
    mesh.materials.append(mat)
    uv = mesh.uv_layers.new(name="Crown")
    uv.data.foreach_set("uv", a["uv"][f].astype("f").ravel())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    mesh.update()
    ob = bpy.data.objects.new("Roots", mesh)
    bpy.context.collection.objects.link(ob)
    attach(ob, rig, {k[5:]: v for k, v in a.items() if k.startswith("skin_")})


def repair_tangents(file):
    """At isolated ribbon corners Mikk can cancel opposite directions.

    Recover the transverse +U direction from the adjacent UV triangle.
    Preserve the V sign and reject a collapsed surface. No changes to the
    animation, skinning, other meshes or any already valid tangents.
    """
    doc = Rig(file)
    idx = next(n["mesh"] for n in doc.doc["nodes"] if n["name"] == "Locks")
    item = doc.doc["meshes"][idx]["primitives"][0]
    attr = item["attributes"]
    tang = doc.array(attr["TANGENT"])
    bad = np.flatnonzero(np.linalg.norm(tang[:, :3], axis=1) < 1e-6)
    if not len(bad):
        return []
    desc = doc.doc["accessors"][attr["TANGENT"]]
    if desc["componentType"] != 5126 or "sparse" in desc or desc["type"] != "VEC4":
        raise ValueError("Unexpected tangent encoding")
    view = doc.doc["bufferViews"][desc["bufferView"]]
    base = doc.offset + view.get("byteOffset", 0) + desc.get("byteOffset", 0)
    pts, uv, normals = (
        doc.array(attr[k]) for k in ("POSITION", "TEXCOORD_0", "NORMAL")
    )
    faces = doc.array(item["indices"]).reshape(-1, 3)
    raw = bytearray(doc.raw)
    for j in bad:
        rows = faces[(faces == j).any(1)]
        local = np.diff(uv[rows].astype(float), axis=1)
        change = np.diff(pts[rows].astype(float), axis=1)
        du = np.linalg.solve(local, change)[:, 0]
        n = normals[j]
        du -= (du @ n)[:, None] * n
        axis = du[np.linalg.norm(du, axis=1).argmax()]
        if np.linalg.norm(axis) < 1e-9 or not np.isfinite(axis).all():
            raise ValueError("Collapsed ribbon tangent")
        struct.pack_into("<3f", raw, base + 16 * int(j), *(axis / np.linalg.norm(axis)))
    tmp = file.with_suffix(".glb.part")
    tmp.write_bytes(raw)
    tmp.replace(file)
    return bad.tolist()


def assemble(name, style, out, *, edited=None):
    start = time.monotonic()
    report = json.loads((out / "fit.json").read_text())
    if (
        report["motion"] != digest(SPEECH / name / "roundtrip.glb")
        or report["donor"] != style
    ):
        raise ValueError("Stale rig")
    bpy.ops.wm.open_mainfile(
        filepath=str(edited or SPEECH / name / "take.blend"), use_scripts=False
    )
    body = bpy.data.objects["Body"]
    rig = body.find_armature()
    if edited:
        # Replace only the generated render layer. Keep the artist's guide
        # object and all other objects, materials, actions and edits.
        old = bpy.data.objects["Locks"]
        keys = old.data.shape_keys
        anim = keys.animation_data
        slots = [(anim.action, anim.action_slot)]
        slots.extend(
            (s.action, s.action_slot) for tr in anim.nla_tracks for s in tr.strips
        )
        keys.animation_data_clear()
        for action, slot in slots:
            action.slots.remove(slot)
        for ob in (old, bpy.data.objects["Roots"]):
            mesh = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            bpy.data.meshes.remove(mesh)
        # Leave any other user of the old materials untouched.
        for label in ["Groom | Fibre atlas", "Groom | Root shadow"]:
            mat = bpy.data.materials.get(label)
            if mat and not mat.users:
                bpy.data.materials.remove(mat)
        bpy.data.objects["Groom Guides"].hide_set(True)
        rig.data.pose_position = "POSE"
    g = dict(np.load(out / "guides.npz"))
    a = dict(np.load(out / "cards.npz"))
    if not edited:
        guides(g, rig, body, Rig(SPEECH / name / "roundtrip.glb"))
    ob = cards(a, out, rig)
    undercoat(out, rig)
    ob["guideFile"] = "guides.npz"
    bpy.context.scene.frame_set(323)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "take.blend"))
    publish(out, subdivide=True)
    file = out / "roundtrip.glb"
    fixed = repair_tangents(file)
    with file.open("rb") as f:
        doc = json.loads(f.read(struct.unpack_from("<I", f.read(20), 12)[0]))
    glbpart = next(n for n in doc["nodes"] if n["name"] == "Locks")
    mesh = doc["meshes"][glbpart["mesh"]]
    p = mesh["primitives"][0]
    mat = doc["materials"][p["material"]]
    check = dict(
        seconds=round(time.monotonic() - start, 2),
        size=file.stat().st_size,
        rebuiltTangents=fixed,
        material=mat,
        attributes=list(p["attributes"]),
        morphs=mesh["extras"]["targetNames"],
        animations=[x["name"] for x in doc["animations"]],
    )
    print(name, style, check, flush=True)
    (out / "publish.json").write_text(json.dumps(check, indent=2))


if __name__ == "__main__":
    for args in arguments():
        assemble(*args)
