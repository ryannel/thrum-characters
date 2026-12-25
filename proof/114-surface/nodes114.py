"""One reversible modifier. All original shape keys and animation stay editable."""

import numpy as np
from fold_layer import Network


def attach(obj, weights, level=2, iterations=4):
    name = "Tongue surface"
    title = "Tongue limit fraction"
    weights = np.asarray(weights, dtype="f")
    if (
        name in obj.modifiers
        or title in obj.data.attributes
        or weights.shape != (len(obj.data.vertices),)
        or not np.isfinite(weights).all()
        or np.any((weights < 0) | (weights > 1))
        or not 1 <= level <= 3
        or not 1 <= iterations <= 8
    ):
        raise ValueError("Check mesh, existing layers and limit weights")
    m = obj.data
    m.attributes.new(title, type="FLOAT", domain="POINT").data.foreach_set(
        "value", np.ascontiguousarray(weights)
    )
    g = Network(obj, name)
    pos = g.node("GeometryNodeInputPosition", -2, 0).outputs["Position"]
    index = g.node("GeometryNodeInputIndex", -2, -1).outputs["Index"]
    base = g.source.outputs[0]

    def limit(obj, passes, x, y):
        sub = g.node("GeometryNodeSubdivisionSurface", x, y)
        g.plug(obj, sub.inputs["Mesh"])
        g.plug(passes, sub.inputs["Level"])
        g.plug(True, sub.inputs["Limit Surface"])
        g.plug(4, sub.inputs["Quality"])
        return sub.outputs["Mesh"]

    def pull(mesh, x, y):
        sample = g.node(
            "GeometryNodeSampleIndex",
            x,
            y,
            data_type="FLOAT_VECTOR",
            domain="POINT",
            clamp=False,
        )
        g.plug(mesh, sample.inputs["Geometry"])
        g.plug(pos, sample.inputs["Value"])
        g.plug(index, sample.inputs["Index"])
        return sample.outputs["Value"]

    def diff(a, b, x, y):
        node = g.node("ShaderNodeVectorMath", x, y, operation="SUBTRACT")
        g.plug(a, node.inputs[0])
        g.plug(b, node.inputs[1])
        return node.outputs[0]

    def shift(mesh, offset, x, y, label):
        node = g.node("GeometryNodeSetPosition", x, y, label=label)
        g.plug(mesh, node.inputs["Geometry"])
        g.plug(offset, node.inputs["Offset"])
        return node.outputs["Geometry"]

    # At every pass we sample the same original vertex indices. Comparing
    # their positions on the evaluated mesh guards this indexing assumption.
    target = pull(base, 0, -2)
    prior = base
    for i in range(iterations):
        j = 1.5 + 5 * i
        surf = limit(prior, 1, j, 1)
        error = diff(target, pull(surf, j + 1.25, 1), j + 2.55, 0.0)
        prior = shift(prior, error, j + 3.75, 2, "Cage residual " + str(i + 1))
    j = 1.5 + 5 * iterations
    change = diff(pull(prior, j, 1), pos, j + 1.3, 1)
    strength = g.attr(title, "FLOAT", -3.8)
    strength.node.location.x = j * 196
    node = g.node("ShaderNodeVectorMath", j + 2.6, 0.5, operation="SCALE")
    g.plug(change, node.inputs[0])
    g.plug(strength, node.inputs["Scale"])
    end = shift(base, node.outputs[0], j + 3.8, 2, "Partial compensation")
    g.plug(limit(end, level, j + 5, 2), g.dest.inputs["Geometry"])
    g.dest.location = ((j + 6.25) * 196, 2 * 186)
    m.update()
    return g.mod
