"""Add an editable, strain-responsive hinge relief layer to a saved Blender master.

The only texture stored is signed height on eight small non-overlapping charts.
Coordinates follow the rest cage. Measure strain on subdivisions of each original
quad if the skeleton is applied first, or on evaluated faces in the other order.
"""

import argparse
import time
import cv2
import numpy as np
from base import catmull, normals, ramp
from target import SUBJECT, read, HOME, write, digest
from hinges import signals, SIDES, JOINTS, Trace, profile
from harness.orbit import rotate
from raster import sample
from inspect_master import open_file, bpy

LAYER = "Joint traces"
REST = "Rest area"
SCALE = 0.0008
ZERO = 32768 / 65535
SPAN = 176.0


def chart(rows, sensor, centre, n, resolution):
    """Sample signed height at texel centres. All lengths are in millimetres."""
    pitch = sensor.view.pitch * 1e3
    scale = SPAN / (pitch * n)
    result = np.zeros((n, n))
    for row in rows:
        curve = Trace(np.asarray(row["uv"]), np.asarray(row["support"]))
        frame = (curve.xy - centre) / scale + 0.5 * n - 0.5
        x, y = np.maximum(0, (frame.min(0) - 10 * n / SPAN).astype(int))
        b, c = np.minimum(n, np.ceil(frame.max(0) + 10 * n / SPAN).astype(int) + 1)
        if b <= x or c <= y:
            continue
        uv = np.mgrid[y:c, x:b][::-1].reshape(2, -1).T
        pos = centre + (uv + 0.5 - 0.5 * n) * scale
        idx, d, u, quality = curve.locate(pos, 9.0 / pitch)
        height = profile(curve, d, u, quality, row["radius"], pitch, resolution, True)
        p = pos[idx]
        field = sensor.fields
        keep = (
            sample(field["valid"].astype("f"), p)
            * (1 - sample(field["exclude"].astype("f"), p))
            * ramp(0.3, 0.61, sample(field["normal"], p)[:, 2])
        )
        result[uv[idx, 1], uv[idx, 0]] += height * keep
    edge = ramp(0.034, 0.12, 0.5 - abs((np.arange(n) + 0.5) / n - 0.5))
    return (0.196 * np.tanh(result / 0.196)) * edge[:, None] * edge[None, :]


def register(src):
    """Approximate the displaced surface at the smooth UV cage's control points."""
    cage = np.load(src / "level0.npz")
    v, q = cage["v"], cage["q"]
    a, q1 = catmull(len(v), q)
    b, q2 = catmull(a.shape[0], q1)
    target = np.load(src / "level2.npz")
    if not np.array_equal(q2, target["q"]):
        raise ValueError("Check chart surface")
    s = b @ a
    w = (s.T @ np.ones(s.shape[0]))[:, None]
    p = v.copy()
    for _ in range(5):
        p += (s.T @ (target["v"] - s @ p)) / w
    return p, q


def atlas(src, observed, out, resolution, tile):
    if resolution < 0.3 or tile < 128 or tile > 2048:
        raise ValueError("Inappropriate atlas settings")
    bank, sensors = signals(observed)
    rig = dict(np.load(src / "joints.npz"))
    v, q = register(src)
    points = v[q].mean(1)
    facing = normals(v, q)[q].mean(1)
    n, m = len(SIDES), len(JOINTS)
    uv = np.full((len(q), 4, 2), 0.001)
    data = np.zeros((n * tile, m * tile))
    best = np.zeros(len(q))
    stats = {}
    for s in sensors:
        key = s.view.name
        if key not in SIDES:
            continue
        i = SIDES.index(key)
        coords = s.view.raw(v, s.cam)[:, :2]
        pitch = s.view.pitch * 1e3
        front = facing @ rotate(s.cam[None])[0][2]
        for j, (anchor, index, *_) in enumerate(JOINTS):
            centre = s.fields["pose"][index, :2]
            rows = bank["views"][key][anchor]
            h = chart(rows, s, centre, tile, resolution)
            data[i * tile : (i + 1) * tile, j * tile : (j + 1) * tile] = h
            dist = np.linalg.norm(points - rig[anchor][0], axis=1)
            w = front * ramp(0.125, 0.098, dist)
            take = w > best
            local = ((coords[q[take]] - centre) * (pitch / SPAN) + 0.5).clip(
                0.019, 0.981
            )
            uv[take] = (local + [j, i]) / [m, n]
            best[take] = w[take]
            stats[key + "/" + anchor] = dict(
                traces=len(rows),
                cells=int(take.sum()),
                range_mm=[float(h.min()), float(h.max())],
            )
    if len(stats) != n * m:
        raise ValueError("Missing cameras")
    uv[:, :, 1] = 1 - uv[:, :, 1]
    texture = out / "creases.png"
    pixels = (
        np.rint(32768 + data * 65535.0 / (SCALE * 1e3)).clip(0, 65535).astype("uint16")
    )
    if not cv2.imwrite(str(texture), pixels) or not np.array_equal(
        pixels, cv2.imread(str(texture), cv2.IMREAD_UNCHANGED)
    ):
        raise ValueError("Check 16-bit fold map")
    return uv, q, texture, stats


class Network:
    def __init__(self, body, name):
        g = bpy.data.node_groups.new(name, "GeometryNodeTree")
        self.mod = body.modifiers.new(name, "NODES")
        self.mod.node_group = self.g = g
        g.interface.new_socket(
            name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
        )
        g.interface.new_socket(
            name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
        )
        self.source = self.node("NodeGroupInput", 0, 2)
        self.dest = self.node("NodeGroupOutput", 11, 2)

    def knob(self, name, value, help_text):
        k = self.g.interface.new_socket(
            name=name, in_out="INPUT", socket_type="NodeSocketFloat"
        )
        k.min_value, k.max_value, k.default_value = 0.0, 2.0, value
        k.description = help_text
        if hasattr(self.mod, "properties"):
            prop = self.mod.properties.inputs[k.identifier]
            prop["value"] = value
        else:
            self.mod[k.identifier] = value
        return self.source.outputs[name]

    def node(self, key, x, y, **settings):
        a = self.g.nodes.new(key)
        a.location = (x * 196, y * 186)
        for k, v in settings.items():
            setattr(a, k, v)
        return a

    def plug(self, source, dest):
        if isinstance(source, bpy.types.NodeSocket):
            self.g.links.new(source, dest)
        else:
            dest.default_value = source

    def op(self, kind, a, b, x, y, title=""):
        n = self.node("ShaderNodeMath", x, y, operation=kind, label=title)
        self.plug(a, n.inputs[0])
        self.plug(b, n.inputs[1])
        return n.outputs[0]

    def attr(self, name, kind, y):
        node = self.node("GeometryNodeInputNamedAttribute", 0, y, data_type=kind)
        node.inputs["Name"].default_value = name
        return node.outputs[0]


def pre_armature(body):
    pre = Network(body, REST)
    pre.dest.location = (730, 372)
    record = pre.node(
        "GeometryNodeStoreNamedAttribute", 2, 2, domain="FACE", data_type="FLOAT"
    )
    pre.plug(pre.source.outputs[0], record.inputs["Geometry"])
    record.inputs["Name"].default_value = "thrum_rest"
    pre.plug(
        pre.node("GeometryNodeInputMeshFaceArea", 0, 0).outputs[0],
        record.inputs["Value"],
    )
    pre.plug(record.outputs[0], pre.dest.inputs[0])
    body.modifiers.move(len(body.modifiers) - 1, body.modifiers.find("Deformation"))


def reference_areas(body):
    """Integrate each original patch in bind pose. Keep its chart ID through subdivision."""
    base = body.data
    n = len(base.polygons)
    tag = base.attributes.new("thrum_face", "INT", "FACE")
    tag.data.foreach_set("value", np.arange(n, dtype="i"))
    base.update()
    bpy.context.scene.frame_set(1)
    graph = bpy.context.evaluated_depsgraph_get()
    graph.update()
    mesh = body.evaluated_get(graph).data
    parent = np.empty(len(mesh.polygons), "i")
    mesh.attributes["thrum_face"].data.foreach_get("value", parent)
    areas = np.empty(len(parent), "f")
    mesh.polygons.foreach_get("area", areas)
    rest = np.bincount(parent, weights=areas, minlength=n)
    if (
        len(rest) != n
        or np.any(rest <= 0)
        or not np.all(np.bincount(parent) == len(parent) // n)
    ):
        raise ValueError("Check patch area reference")
    attr = base.attributes.new("thrum_rest", "FLOAT", "FACE")
    attr.data.foreach_set("value", rest.astype("f"))
    base.update()


def install(body, uv, q, texture, gain, response):
    mesh = body.data
    original = mesh.uv_layers.active
    if LAYER in mesh.uv_layers:
        raise ValueError("Duplicate relief")
    indices = np.empty(len(mesh.loops), dtype="i")
    mesh.loops.foreach_get("vertex_index", indices)
    if not np.array_equal(indices, q.ravel()):
        raise ValueError("Check chart topology")
    layer = mesh.uv_layers.new(name=LAYER, do_init=False)
    layer.uv.foreach_set("vector", np.ascontiguousarray(uv, dtype="f").ravel())
    mesh.uv_layers.active = original
    original.active_render = True
    mesh.update()
    img = bpy.data.images.load(str(texture), check_existing=False)
    img.name = "Joint traces · signed height"
    img.colorspace_settings.name = "Non-Color"
    img.pack()
    if not img.packed_file:
        raise ValueError("Missing packed height")
    cage_first = body.modifiers.find("Deformation") < body.modifiers.find(
        "Sculpt detail"
    )
    if cage_first:
        reference_areas(body)
    else:
        pre_armature(body)

    g = Network(body, LAYER)
    depth = g.knob(
        "Depth",
        gain,
        "Strength of signed relief on elbows and knees. Set to zero for the plain sculpt.",
    )
    strain = g.knob(
        "Response",
        response,
        "Extra relief on compression, less on extension. Zero keeps the neutral relief.",
    )
    # Sample colour on face corners so chart borders do not interpolate across tiles.
    tex = g.node(
        "GeometryNodeImageTexture", 1.3, -4, interpolation="Linear", extension="EXTEND"
    )
    tex.inputs["Image"].default_value = img
    g.plug(g.attr(LAYER, "FLOAT_VECTOR", -4), tex.inputs["Vector"])
    corners = g.node(
        "GeometryNodeFieldOnDomain", 2.5, -4, domain="CORNER", data_type="FLOAT"
    )
    g.plug(tex.outputs["Color"], corners.inputs[0])
    signed = g.op("SUBTRACT", corners.outputs[0], ZERO, 3.8, -4, "Signed height")
    # Texture decodes linear sixteen-bit values. The rest of the atlas is zero.
    size = g.op("MULTIPLY", signed, SCALE, 5, -4, "Metres")
    strength = g.op("MULTIPLY", size, depth, 6, -3)
    current = g.node("GeometryNodeInputMeshFaceArea", 0, 0).outputs[0]
    if cage_first:
        group = g.node(
            "GeometryNodeAccumulateField", 0.14, -1.69, domain="FACE", data_type="FLOAT"
        )
        g.plug(current, group.inputs["Value"])
        g.plug(g.attr("thrum_face", "INT", -2.85), group.inputs["Group ID"])
        current = group.outputs["Total"]
    ratio = g.op("DIVIDE", current, g.attr("thrum_rest", "FLOAT", -1), 1.25, 0)
    face = g.node("GeometryNodeFieldOnDomain", 2.4, 0, domain="FACE", data_type="FLOAT")
    g.plug(ratio, face.inputs[0])
    compression = g.op("SUBTRACT", 1.0, face.outputs[0], 3.5, 0, "Compression")
    delta = g.op("MULTIPLY", compression, strain, 4.6, 0)
    factor = g.op("ADD", delta, 1.0, 5.6, 0)
    factor = g.op("MAXIMUM", factor, 0.32, 6.6, 0)
    factor = g.op("MINIMUM", factor, 1.66, 7.6, 0)
    amplitude = g.op("MULTIPLY", strength, factor, 7.6, -2)
    off = g.node("ShaderNodeVectorMath", 8.6, 0, operation="SCALE")
    g.plug(g.node("GeometryNodeInputNormal", 7.5, 1.1).outputs[0], off.inputs[0])
    g.plug(amplitude, off.inputs["Scale"])
    disp = g.node("GeometryNodeSetPosition", 9, 2)
    g.plug(g.source.outputs["Geometry"], disp.inputs[0])
    g.plug(off.outputs[0], disp.inputs["Offset"])
    clean = g.node("GeometryNodeRemoveAttribute", 10, 2)
    g.plug(disp.outputs[0], clean.inputs[0])
    clean.inputs["Name"].default_value = "thrum_rest"
    result = clean.outputs[0]
    if cage_first:
        discard = g.node("GeometryNodeRemoveAttribute", 11, 2)
        discard.inputs["Name"].default_value = "thrum_face"
        g.plug(result, discard.inputs[0])
        result = discard.outputs[0]
        g.dest.location = (12 * 196, 2 * 186)
    g.plug(result, g.dest.inputs[0])
    body.modifiers.active = body.modifiers["Sculpt detail"]
    bpy.data.texts["Read me"].write(
        "\n\nJoint traces on Master has two sliders. Depth controls relief of lines traced in the reference. Response varies the relief with local area change under the rig. Zero both to disable. Keep the modifier order intact. The height atlas is packed.\n"
    )


def main(source, master, label, observed, resolution, tile, gain, response):
    t0 = time.monotonic()
    out, src, base = HOME / label, HOME / source, HOME / master
    if out in (src, base) or not all(0 <= x <= 2 for x in (gain, response)):
        raise ValueError("Choose new output and gains within bounds")
    out.mkdir(exist_ok=True, parents=True)
    ref = HOME / observed
    uv, q, texture, stats = atlas(src, ref, out, resolution, tile)
    print("traces", sum(d["traces"] for d in stats.values()), flush=True)
    body, _ = open_file(base)
    install(body, uv, q, texture, gain, response)
    path = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    data = read(base / "master.json")
    data["folds"] = dict(
        source=source,
        master=master,
        parent=data["sha256"],
        observation=digest(ref / "hinges.json"),
        atlas=digest(texture),
        charts=stats,
        resolution=resolution,
        tile=tile,
        gain=gain,
        response=response,
        seconds=time.monotonic() - t0,
    )
    data["sha256"] = digest(path)
    write(out / "master.json", data)
    print("seconds", data["folds"]["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="levelled")
    cli.add_argument("--master", default="anatomy4")
    cli.add_argument("--observed", default="kinks")
    cli.add_argument("--label", required=True)
    cli.add_argument("--resolution", type=float, default=0.98)
    cli.add_argument("--tile", type=int, default=768)
    cli.add_argument("--gain", type=float, default=1.0)
    cli.add_argument("--response", type=float, default=1.5)
    main(**vars(cli.parse_args()))
