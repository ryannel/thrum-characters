"""Directional detail stored on material points of the animated mesh.

Multiple signed full-state displacements blend by exposure, with a neutral
remainder. Controls, the rest map and each action map stay editable. No
lighting, RGB image, per-frame screen projection or camera driver at runtime.
"""

import numpy as np
from base import ramp

SPAN_MM = 1.6


def coordinates(plane, cam, frame, cage, limit, protect):
    """Project once from the measured pose to a material corner attribute.

    The limit and cage projections have separate jobs. The former tests
    visibility and the latter interpolates through subdivision.
    """
    if cage.shape != limit.shape or cage.shape != (len(protect), 3):
        raise ValueError("Check pose correspondence")
    p = plane.clip(cam.project(limit))
    a = plane.clip(cam.project(cage))
    xy = (a[:, :2] + 0.5) / plane.size
    uv = np.c_[xy[:, 0], 1.0 - xy[:, 1], np.zeros(len(p))]
    ix = np.rint(p[:, :2]).astype(int)
    ok = ((ix >= 1) & (ix < np.asarray(plane.size) - 1)).all(1)
    x, y = ix[ok].T
    accept = np.zeros(len(p))
    accept[ok] = (
        ramp(3.0, 0.9, abs(p[ok, 2] - frame.depth[y, x]))
        * (frame.part[y, x] == 1)
        * ramp(0.34, 0.74, frame.normal[y, x, 2])
    )
    gain = accept * protect
    if (
        not np.isfinite(uv).all()
        or not np.isfinite(gain).all()
        or not np.any(gain > 0.6)
    ):
        raise ValueError("No visible controls")
    return uv, gain


def store(attr, name, kind, field):
    if attr.get(name) is not None:
        raise ValueError("Conflicting projection")
    a = attr.new(name, type=kind, domain="POINT")
    a.data.foreach_set(
        "value" if kind == "FLOAT" else "vector",
        np.ascontiguousarray(field, dtype="f").ravel(),
    )


def attach(body, out, table, controls, gain=1.0, label="Fine folds"):
    from surface100 import pack, ZERO, SPAN
    from fold_layer import Network

    if set(table) != {"rest", *controls} or not controls or label in body.modifiers:
        raise ValueError("Missing or duplicate gesture")
    g = Network(body, label)
    plate = {}
    values = {}
    total = 0.0
    for i, name in enumerate(["rest", *controls]):
        h, uv, w = table[name]
        title = label + " " + name
        if not np.isfinite(h).all() or not np.all((w >= 0.0) & (w <= 1.0)):
            raise ValueError("Invalid relief")
        stamp = pack(out, "Fold_" + name, h * (SPAN / SPAN_MM))
        store(body.data.attributes, title + " coordinates", "FLOAT_VECTOR", uv)
        store(body.data.attributes, title + " gain", "FLOAT", w)
        y = -2.2 - 3.1 * i
        knob = g.knob(name.capitalize(), gain, "Amount of " + name + " relief")
        tex = g.node(
            "GeometryNodeImageTexture",
            1.3,
            y,
            interpolation="Linear",
            extension="EXTEND",
        )
        tex.inputs["Image"].default_value = stamp
        g.plug(g.attr(title + " coordinates", "FLOAT_VECTOR", y), tex.inputs["Vector"])
        d = g.op("SUBTRACT", tex.outputs["Color"], ZERO, 2.4, y, "Signed height")
        d = g.op(
            "MULTIPLY",
            d,
            g.attr(title + " gain", "FLOAT", y - 1.6),
            3.3,
            y,
            "Visible skin",
        )
        plate[name] = g.op("MULTIPLY", d, knob, 4.35, y, "Amount")
        if name == "rest":
            continue
        control = controls[name]
        node = g.node("ShaderNodeValue", 2.4, y - 1.52, label=control)
        prop = node.outputs[0]
        prop.default_value = 0.0
        dr = prop.driver_add("default_value").driver
        dr.type = "AVERAGE"
        var = dr.variables.new()
        var.type = "SINGLE_PROP"
        dest = var.targets[0]
        dest.id_type = "KEY"
        dest.id = body.data.shape_keys
        dest.data_path = body.data.shape_keys.key_blocks[control].path_from_id("value")
        values[name] = g.op("MAXIMUM", prop, 0.0, 4.35, y - 1.35, "Weight")
        total = g.op("ADD", values[name], total, 5.55, y - 1.35, "Pose mix")
    denom = g.op("MAXIMUM", total, 1.0, 6.6, -1.34, "Normalize")
    rest = g.op("SUBTRACT", denom, total, 7.65, -1.34, "Rest")
    weighted = g.op("MULTIPLY", plate["rest"], rest, 8.66, -2.36, "Neutral")
    for j, k in enumerate(controls):
        y = -5.3 - j * 3.1
        value = g.op("MULTIPLY", plate[k], values[k], 7.45, y, "Pose")
        weighted = g.op("ADD", weighted, value, 8.66, y, "Blend")
    z = g.op("DIVIDE", weighted, denom, 10.0, -3.0, "Normalize")
    z = g.op("MULTIPLY", z, SPAN_MM * 0.001, 11.0, -2.95, "Metres")
    d = g.node("ShaderNodeVectorMath", 12.2, 0.0, operation="SCALE")
    g.plug(g.node("GeometryNodeInputNormal", 10.0, 0.0).outputs[0], d.inputs[0])
    g.plug(z, d.inputs["Scale"])
    offset = g.node("GeometryNodeSetPosition", 13.4, 2.0)
    g.plug(g.source.outputs["Geometry"], offset.inputs[0])
    g.plug(d.outputs[0], offset.inputs["Offset"])
    g.plug(offset.outputs[0], g.dest.inputs[0])
    g.dest.location.x = 15.0 * 196.0
    body.data.update()
