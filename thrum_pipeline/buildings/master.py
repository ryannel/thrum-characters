"""Blender authoring and portable export. Run in an isolated Python process."""

import bpy
from mathutils import Vector

from .surfaces import MATERIALS, TILES


def linear(hexcode):
    return [
        ((int(hexcode[i : i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4 for i in (0, 2, 4)
    ]


def materials(directory):
    result = {}
    for name, (color, roughness, metallic, tile) in MATERIALS.items():
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        tree = mat.node_tree
        bs = tree.nodes.get("Principled BSDF")
        rgba = [*linear(color), 1]
        mat.diffuse_color = rgba
        bs.inputs["Base Color"].default_value = rgba
        bs.inputs["Roughness"].default_value = roughness
        bs.inputs["Metallic"].default_value = metallic
        if name == "Glazing":
            mat.surface_render_method = "BLENDED"
            bs.inputs["Alpha"].default_value = 0.32
        if tile:
            for channel in ("color", "normal"):
                node = tree.nodes.new("ShaderNodeTexImage")
                node.image = bpy.data.images.load(
                    str(directory / f"{tile}_{channel}.png"), check_existing=True
                )
                if channel == "normal":
                    node.location = (-970, -390)
                    node.image.colorspace_settings.name = "Non-Color"
                    normal = tree.nodes.new("ShaderNodeNormalMap")
                    normal.location = (-545, -390)
                    tree.links.new(node.outputs[0], normal.inputs["Color"])
                    tree.links.new(normal.outputs[0], bs.inputs["Normal"])
                else:
                    node.location = (-970, 0)
                    output = node.outputs[0]
                    if color != "ffffff":
                        mix = tree.nodes.new("ShaderNodeMix")
                        mix.data_type = "RGBA"
                        mix.location = (-545, 0)
                        mix.blend_type = "MULTIPLY"
                        mix.inputs[0].default_value = 1
                        mix.inputs[7].default_value = rgba
                        tree.links.new(output, mix.inputs[6])
                        output = mix.outputs[2]
                    tree.links.new(output, bs.inputs["Base Color"])
        result[name] = mat
    return result


def unwrap(mesh, pivot, slope, runtime=False):
    if runtime and mesh.get("preserve_uv") and mesh.uv_layers.active:
        return
    uv = mesh.uv_layers.active or mesh.uv_layers.new(name="Metres")
    for face in mesh.polygons:
        mat = mesh.materials[face.material_index].name
        tile = MATERIALS[mat][-1]
        sx, sy = TILES.get(tile, (1, 1))
        n = face.normal
        axis = max(range(3), key=lambda j: abs(n[j]))
        if mat == "Oak":
            if runtime and face.area > 0.0001:
                continue
            # Use the long dimension of the cut timber, including diagonal braces.
            edges = [
                mesh.vertices[a].co - mesh.vertices[b].co for a, b in face.edge_keys
            ]
            grain = max(edges, key=lambda edge: edge.length_squared).normalized()
            across = n.cross(grain)
        for i in face.loop_indices:
            x, y, z = mesh.vertices[mesh.loops[i].vertex_index].co + Vector(pivot)
            u, v = ((y, z), (x, z), (x, y))[axis]
            if (tile == "slate" or mat == "Boards") and axis == 2:
                u, v = y, -abs(x) * (1 + slope**2) ** 0.5
            elif mat == "Oak":
                u, v = across.dot((x, y, z)), grain.dot((x, y, z))
            uv.data[i].uv = (u / sx, v / sy)


def populate(s, directory):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mats = materials(directory)
    groups = {}
    for name, part in s.parts.items():
        category = name.split(".")[0]
        if category not in groups:
            groups[category] = bpy.data.collections.new(category)
            bpy.context.scene.collection.children.link(groups[category])
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(
            [Vector(v) - Vector(part.pivot) for v in part.vertices], [], part.faces
        )
        mesh.update()
        if mesh.validate():
            raise ValueError(f"Invalid mesh {name}")
        slots = list(dict.fromkeys(part.materials))
        for m in slots:
            mesh.materials.append(mats[m])
        for face, m in zip(mesh.polygons, part.materials):
            face.material_index = slots.index(m)
        unwrap(mesh, part.pivot, s.rise / s.a)
        obj = bpy.data.objects.new(name, mesh)
        groups[category].objects.link(obj)
        obj.location = part.pivot
        if part.bevel:
            mod = obj.modifiers.new("Edge radius", "BEVEL")
            mod.width = part.bevel
            mod.segments = 1
            mod.harden_normals = True
        if name in s.doors:
            obj["swing_degrees"] = s.doors[name]["degrees"]
    bpy.context.view_layer.update()


def save(out, slope, compact=False, finish_uv=None):
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    if compact:
        for obj in bpy.context.scene.objects:
            obj.modifiers.clear()
    else:
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "master.blend"), compress=True)
    for obj in bpy.context.scene.objects:
        obj.modifiers.new("Runtime triangles", "TRIANGULATE")
    bpy.ops.object.select_all(action="SELECT")
    bpy.context.view_layer.objects.active = bpy.context.scene.objects[0]
    bpy.ops.object.convert(target="MESH")

    for obj in bpy.context.scene.objects:
        unwrap(obj.data, obj.location, slope, True)
        if finish_uv:
            finish_uv(obj)
        obj.data.update()
    bpy.ops.export_scene.gltf(
        filepath=str(out / "building.glb"),
        export_format="GLB",
        export_apply=True,
        export_extras=True,
        export_yup=True,
        export_image_format="AUTO",
        export_tangents=True,
    )
