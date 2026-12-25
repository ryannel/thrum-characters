"""Transparent cornea, posterior interface, iris and pupil cup in Cycles.

These are study materials. The angle-dependent effect comes from the two
physical surfaces. Preserve the contact mesh and its existing triangle IDs.
"""

import numpy as np
from inspect_master import bpy
from master import AXES


def glass(material, ratio):
    if not 1.0 < ratio < 1.6:
        raise ValueError("Check optical index")
    if material.node_tree is None:
        material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()

    def node(t, u, v):
        n = tree.nodes.new(t)
        n.location = (u, v)
        return n

    transmit = node("ShaderNodeBsdfGlass", -290, -160)
    transmit.inputs["IOR"].default_value = ratio
    transmit.inputs["Roughness"].default_value = 0.009
    transmit.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    transparent = node("ShaderNodeBsdfTransparent", -290, -400)
    ray = node("ShaderNodeLightPath", -310, 260)
    mix = node("ShaderNodeMixShader", 20, 0)
    tree.links.new(ray.outputs["Is Shadow Ray"], mix.inputs[0])
    tree.links.new(transmit.outputs[0], mix.inputs[1])
    tree.links.new(transparent.outputs[0], mix.inputs[2])
    out = node("ShaderNodeOutputMaterial", 300, 0)
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    material.diffuse_color = (0.55, 0.59, 0.63, 0.1)
    return material


def solid(name, value, roughness):
    material = bpy.data.materials.new(name)
    if material.node_tree is None:
        material.use_nodes = True
    material.diffuse_color = (*value, 1.0)
    s = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    s.inputs["Base Color"].default_value = material.diffuse_color
    s.inputs["Roughness"].default_value = roughness
    s.inputs["Specular IOR Level"].default_value = 0.05
    return material


def inside(doc, n=96):
    """Build a circular stop with a shallow dark cup. Optical dimensions in mm."""
    from harness.entrance import Chamber

    m = Chamber()
    origin = np.asarray(doc["apex"])
    a = float(doc["opening"])
    b = float(doc["limbus"])
    if n < 24 or n % 4 or not np.allclose(doc["forward"], [0, 0, 1.0], atol=1.0e-5):
        raise ValueError("Check optical alignment")
    ring = 2.0 * np.pi * np.arange(n) / n
    xy = np.c_[np.cos(ring), np.sin(ring)]
    parts = []
    p = []
    faces = []

    def spin(meridian, sign=1):
        previous = None
        for radius, z, code in meridian:
            now = len(p)
            if previous is None:
                if radius != 0.0:
                    raise ValueError("Missing axis")
                p.append([0.0, 0.0, z])
            else:
                p.extend(np.c_[xy * radius, np.full(n, z)].tolist())
                for i in range(n):
                    j = (i + 1) % n
                    loop = (
                        [previous, now + i, now + j]
                        if now - previous == 1
                        else [previous + i, now + i, now + j, previous + j]
                    )
                    faces.append(loop[::sign])
                    parts.append(code)
            previous = now

    # In Cycles the second interface is seen from the denser side. Its
    # outward normal faces the iris. End it just in front of the stop.
    q = m.stop - m.posterior.depth - 0.015
    rim = min(
        b - 0.025,
        np.sqrt(2.0 * m.posterior.radius * q - (1.0 + m.posterior.conic) * q * q),
    )
    radii = np.linspace(0.0, rim, 33)
    spin([(r, -m.posterior.depth - m.posterior.sag(r), 0) for r in radii], -1)
    # A dark cup and thin pupillary ruff. The iris disc closes against
    # the globe with a dark peripheral skirt behind the limbal edge.
    outer = -m.anterior.sag(b)
    if not 0.6 < a < rim - 0.6 or outer < -m.stop + 0.15:
        raise ValueError("Check stop and limbus")
    spin(
        [
            (0.0, -m.stop - 0.48, 1),
            (a, -m.stop - 0.48, 1),
            (a, -m.stop, 1),
            (a + 0.07, -m.stop, 3),
            (a + 0.24, -m.stop - 0.017, 2),
            (b - 0.60, -m.stop, 2),
            (b - 0.18, -m.stop + 0.005, 3),
            (b, -m.stop, 3),
            (b, outer - 0.012, 3),
        ]
    )
    return (
        (np.asarray(p) + origin) @ AXES.T * 0.001,
        faces,
        np.asarray(parts, dtype="i"),
    )


def attach(eye, rig, details, materials):
    v, faces, idx = inside(details)
    mesh = bpy.data.meshes.new("Aperture " + eye.name)
    mesh.from_pydata(v.tolist(), [], faces)
    for m in materials:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", idx)
    mesh.polygons.foreach_set("use_smooth", np.asarray(idx == 0, dtype=bool))
    mesh.update()
    obj = bpy.data.objects.new("Chamber " + eye.name, mesh)
    eye.users_collection[0].objects.link(obj)
    obj.parent = rig
    obj.matrix_parent_inverse = eye.matrix_parent_inverse.copy()
    obj.matrix_basis = eye.matrix_basis.copy()
    obj.vertex_groups.new(name=eye.name).add(list(range(len(v))), 1.0, "REPLACE")
    mod = obj.modifiers.new("Follow eye", "ARMATURE")
    mod.object = rig
    obj["Optical assembly"] = eye.name
    obj["Stop radius mm"] = float(details["opening"])
    obj["Study"] = "Schematic optical interior. Iris pigmentation is a neutral proxy."
    return obj


def install(eyes, rig):
    index = eyes["Left"]["chamber"]
    if index != eyes["Right"]["chamber"]:
        raise ValueError("Different optical media")
    for name in ("Iris relief", "Pupil relief"):
        glass(bpy.data.materials[name], index["cornea"])
    mats = [
        glass(
            bpy.data.materials.new("Aqueous interface"),
            index["cornea"] / index["aqueous"],
        ),
        solid("Pupil cup", (0.004, 0.004, 0.004), 0.65),
        solid("Iris disc", (0.18, 0.19, 0.18), 0.56),
        solid("Iris perimeter", (0.048, 0.052, 0.048), 0.52),
    ]
    for side, doc in eyes.items():
        attach(bpy.data.objects["Eye" + side], rig, doc, mats)
    bpy.context.scene.render.engine = "CYCLES"
    bpy.context.scene.cycles.transmission_bounces = 6
    bpy.context.scene.cycles.max_bounces = 8
