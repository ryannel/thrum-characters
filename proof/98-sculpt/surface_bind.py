"""Read the actual control skin and the order of the evaluated export vertices."""

import bpy
import numpy as np
from scipy import sparse
from base import catmull
from harness.elastic import limit_operator
from multires import mapping, add_grid, LABEL, get_mesh, array


def read_weights(body, mesh, names):
    groups = {
        g.index: names.index(g.name) for g in body.vertex_groups if g.name in names
    }
    weights = np.zeros((len(mesh.vertices), len(names)))
    for i, vert in enumerate(mesh.vertices):
        for row in vert.groups:
            if row.group in groups:
                weights[i, groups[row.group]] = row.weight
    if not np.allclose(weights.sum(1), 1.0, atol=0.00002):
        raise ValueError("Unbound or non-normalised vertex")
    return weights / weights.sum(1, keepdims=True)


def read_base(body):
    mesh = body.data
    if len(mesh.loops) != 4 * len(mesh.polygons):
        raise ValueError("Expected the original quad control mesh")
    q = np.empty((len(mesh.polygons), 4), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", q.ravel())
    return array(mesh), q


def stencil(body, base, q):
    """Catmull–Clark operator to the exact exported vertex order, including welds."""
    detail = body.modifiers["Sculpt detail"]
    arm = body.modifiers["Deformation"]
    level = detail.levels
    if not level:
        return sparse.eye(len(base), format="csr")
    op, quad = catmull(len(base), q)
    for _ in range(1, level):
        child, quad = catmull(op.shape[0], quad)
        op = child @ op
    uv, active, visible = (
        detail.uv_smooth,
        body.data.uv_layers.active_index,
        arm.show_viewport,
    )
    mesh = None
    add_grid(body.data)
    try:
        arm.show_viewport = False
        detail.uv_smooth = "NONE"
        mesh = get_mesh(body)
        ids = mapping(mesh, q, quad, level)
        return (limit_operator(quad, op.shape[0]) @ op).tocsr()[ids]
    finally:
        if mesh is not None:
            bpy.data.meshes.remove(mesh)
        detail.uv_smooth = uv
        body.data.uv_layers.remove(body.data.uv_layers[LABEL])
        body.data.uv_layers.active_index = active
        arm.show_viewport = visible


def read_skeleton(rig):
    names = list(rig.data.bones.keys())
    heads = np.array([b.head_local for b in rig.data.bones], dtype=float)
    parent = np.array(
        [names.index(b.parent.name) if b.parent else -1 for b in rig.data.bones]
    )
    return names, heads, parent


def bind(body, rig):
    if not np.allclose(np.array(body.matrix_world), np.array(rig.matrix_world)):
        raise ValueError("Unaligned rig")
    v, q = read_base(body)
    names, pivot, parent = read_skeleton(rig)
    cage = read_weights(body, body.data, names)
    op = stencil(body, v, q)
    return dict(v=v, q=q, names=names, pivot=pivot, parent=parent, cage=cage, op=op)


def matrices(body, rig, names):
    world = body.matrix_world.inverted() @ rig.matrix_world
    return np.array(
        [
            world
            @ rig.pose.bones[name].matrix
            @ rig.data.bones[name].matrix_local.inverted()
            @ world.inverted()
            for name in names
        ]
    )[:, :3]


def mount(body, names, weights):
    """Replace interpolated cage groups with the fitted four-influence skin."""
    if (
        len(body.data.vertices) != len(weights)
        or not np.allclose(weights.sum(1), 1.0)
        or weights.min() < 0
    ):
        raise ValueError("Check reduced skin")
    ids = list(range(len(weights)))
    for i, name in enumerate(names):
        group = body.vertex_groups.get(name)
        used = np.flatnonzero(weights[:, i] > 0.0)
        if group is not None:
            group.remove(ids)
        if not len(used):
            continue
        if group is None:
            group = body.vertex_groups.new(name=name)
        for j in used:
            group.add([int(j)], float(weights[j, i]), "REPLACE")
    measured = read_weights(body, body.data, names)
    if np.max(abs(measured - weights)) > 2.0e-6:
        raise ValueError("Weight assignment failed")
