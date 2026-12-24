"""Read the actual post-Multires skin weights and restore coarse editing settings."""

import numpy as np
from multires import mapping, add_grid, LABEL, get_mesh, array
from base import catmull
from harness.jointfit import Surface
import bpy


def skin_sample(body, v, q, space, axes, level=1):
    armature = body.modifiers["Deformation"]
    mod = body.modifiers["Sculpt detail"]
    render, uv, visible = mod.levels, mod.uv_smooth, armature.show_viewport
    mesh = None
    add_grid(body.data)
    try:
        armature.show_viewport = False
        mod.levels = level
        mod.uv_smooth = "NONE"
        mesh = get_mesh(body)
        op, quad = catmull(len(v), q)
        for _ in range(1, level):
            next_op, quad = catmull(op.shape[0], quad)
            op = next_op @ op
        ids = mapping(mesh, q, quad, level)
        n = len(ids)
        names = space.bones[:-2]
        group = {
            g.index: list(names).index(g.name)
            for g in body.vertex_groups
            if g.name in names
        }
        ref = np.empty((n, 3))
        ref[ids] = array(mesh) @ axes
        w = np.zeros((n, len(names)))
        for item, i in zip(mesh.vertices, ids):
            for value in item.groups:
                if value.group in group:
                    w[i, group[value.group]] = value.weight
        w /= np.maximum(1.0e-8, w.sum(1, keepdims=True))
        if not np.allclose(w.sum(1), 1.0):
            raise ValueError("Unbound vertex")
        return Surface(v, q, ref, quad, op, w, names, space.parents)
    finally:
        if mesh is not None:
            bpy.data.meshes.remove(mesh)
        mod.levels = render
        mod.uv_smooth = uv
        body.data.uv_layers.remove(body.data.uv_layers[LABEL])
        body.data.uv_layers.active_index = 0
        armature.show_viewport = visible
