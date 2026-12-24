"""Transfer differential layers by shared quad coordinates into Blender Multires."""

import numpy as np
from base import catmull

LABEL = "Temporary corner grid"


def refinement(q, refined, ids, sub):
    """Match child patch IDs by ordered parent faces. A coincident point need not be a weld."""
    inv = np.full(q.max() + 1, -1)
    inv[ids] = np.arange(len(ids))
    tag = (inv[q] >= 0).all(1)
    if not np.array_equal(inv[q[tag]], sub):
        raise ValueError("Check surface chart")
    op, quad = catmull(len(ids), sub)
    refined_ids = refined.reshape(-1, 4, 4)[tag].ravel()
    chosen = np.empty(op.shape[0], int)
    chosen[quad.ravel()] = refined_ids
    if not np.array_equal(chosen[quad.ravel()], refined_ids) or len(
        np.unique(chosen)
    ) != len(chosen):
        raise ValueError("Changed topology at a weld")
    return chosen, quad, op


def corners(count, level):
    # Unique chart for every quad, separated by a one-unit gutter.
    ix = np.arange(count, dtype=int)
    origin = 2 * np.column_stack([ix % 128, ix // 128])
    uv = (origin[:, None] + [[0, 0], [1, 0], [1, 1], [0, 1]]) * (2**level)
    for i in range(level):
        edges = (uv + np.roll(uv, -1, axis=1)) // 2
        centre = np.broadcast_to(uv.sum(1, keepdims=True) // 4, uv.shape)
        uv = np.stack([uv, edges, centre, np.roll(edges, 1, axis=1)], axis=2).reshape(
            -1, 4, 2
        )
    return uv


def lookup(q0, q, level, loops, uv, vertices):
    """Match every loop independently. Reject a single ambiguous weld or permutation."""
    span = 2**level
    coords = corners(len(q0), level).reshape(-1, 2)
    foreign = np.rint(uv * span).astype(int)
    if np.max(abs(uv * span - foreign)) > 1.0e-3:
        raise ValueError("Nonlinear generated UV")

    def key(c):
        return c[:, 0] + span * 256 * c[:, 1]

    src = key(coords)
    dst = key(foreign)
    if len(src) != len(loops) or len(src) != len(dst):
        raise ValueError("Topology mismatch")
    table = np.full(max(src.max(), dst.max()) + 1, -1, dtype=np.int32)
    table[src] = q.ravel()
    answer = np.full(vertices, -1, dtype=np.int32)
    answer[loops] = table[dst]
    if (
        (answer < 0).any()
        or np.unique(answer).size != vertices
        or not np.array_equal(answer[loops], table[dst])
    ):
        raise ValueError("Multires correspondence is incomplete")
    return answer


def limit(v, q):
    # Catmull-Clark limit on a closed quad mesh (all valences, no creases).
    a = q.ravel()
    sides = np.roll(q, -1, axis=1).ravel()
    corners = np.roll(q, -2, axis=1).ravel()
    degree = np.bincount(a, minlength=len(v))[:, None]
    total = np.zeros_like(v)
    np.add.at(total, a, 4 * v[sides] + v[corners])
    return (v * degree**2 + total) / (degree * (degree + 5))


def chain(base, q, layers):
    raw = base.copy()
    for i, row in enumerate(layers):
        op, q = catmull(len(raw), q)
        raw = op @ raw
        if not np.array_equal(row["q"], q) or len(raw) != len(row["v"]):
            raise ValueError("Wrong subdivision topology at level " + str(i + 1))
    return limit(raw, q), limit(layers[-1]["v"], q), q


def add_grid(mesh):
    uv = mesh.uv_layers.new(name=LABEL)
    uv.data.foreach_set(
        "uv", np.ascontiguousarray(corners(len(mesh.polygons), 0), dtype="f").ravel()
    )
    mesh.update()


def mapping(mesh, q0, q, level):
    loops = np.empty(len(mesh.loops), dtype=np.int32)
    uv = np.empty((len(loops), 2), "f")
    mesh.loops.foreach_get("vertex_index", loops)
    mesh.uv_layers[LABEL].data.foreach_get("uv", uv.ravel())
    return lookup(q0, q, level, loops, uv, len(mesh.vertices))


def array(mesh):
    v = np.empty((len(mesh.vertices), 3), "f")
    mesh.vertices.foreach_get("co", v.ravel())
    return v.astype(float)


def select(obj):
    import bpy

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def get_mesh(body):
    import bpy

    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    graph.update()
    return bpy.data.meshes.new_from_object(
        body.evaluated_get(graph), preserve_all_data_layers=True, depsgraph=graph
    )


def attach(body, base, q0, layers, axes):
    import bpy

    if not layers:
        return {}
    select(body)
    level = len(layers)
    raw, goal, q = chain(base, q0, layers)
    add_grid(body.data)
    armature = next(m for m in body.modifiers if m.type == "ARMATURE")
    armature.show_viewport = False
    mod = body.modifiers.new("Sculpt detail", "MULTIRES")
    bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
    mod.uv_smooth = "NONE"
    for _ in range(level):
        if "FINISHED" not in bpy.ops.object.multires_subdivide(
            modifier=mod.name, mode="CATMULL_CLARK"
        ):
            raise ValueError("Cannot create subdivision level")
    mod.levels = level
    mod.render_levels = level
    mod.sculpt_levels = level
    mesh = get_mesh(body)
    ids = mapping(mesh, q0, q, level)
    coarse = array(mesh)
    ideal = axes(raw)[ids]
    residual = np.linalg.norm(coarse - ideal, axis=1) * 1000
    print("Subdiv limit mm", np.percentile(residual, [50, 99, 100]), flush=True)
    if residual.max() > 0.005:
        raise ValueError("Check neutral morph weights and corner correspondence")
    desired = coarse + axes(goal - raw)[ids]
    mesh.vertices.foreach_set("co", np.ascontiguousarray(desired, dtype="f").ravel())
    mesh.update()
    target = bpy.data.objects.new("Detail transfer", mesh)
    bpy.context.collection.objects.link(target)
    target.select_set(True)
    bpy.context.view_layer.update()
    result = bpy.ops.object.multires_reshape(modifier=mod.name)
    if "FINISHED" not in result:
        raise ValueError("Blender refused Multires displacement")
    bpy.data.objects.remove(target, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    readback = get_mesh(body)
    actual = array(readback)
    bpy.data.meshes.remove(readback)
    delta = np.linalg.norm(actual - desired, axis=1) * 1000
    info = dict(
        levels=level,
        points=len(ids),
        preexisting_max_mm=float(residual.max()),
        displacement_max_mm=float(
            np.linalg.norm(desired - coarse, axis=1).max() * 1000
        ),
        roundtrip_mm=np.percentile(delta, [50, 95, 99, 100]).tolist(),
    )
    print("reshape", info, flush=True)
    if delta.max() > 0.04:
        raise ValueError("Excessive Multires reshape error")
    body.data.uv_layers.remove(body.data.uv_layers[LABEL])
    body.data.uv_layers.active_index = 0
    mod.uv_smooth = "PRESERVE_BOUNDARIES"
    armature.show_viewport = True
    return info
