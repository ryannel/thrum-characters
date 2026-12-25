"""Install the optical shell and an eye-driven lid layer on a fresh editable copy."""

from dataclasses import asdict
import argparse
from time import monotonic
import numpy as np
from target import read, write, HOME, SUBJECT, digest
from installed import prepare
from master import AXES, write_coords
from multires import array
from inspect_master import bpy, open_file
from fold_layer import Network
from harness.entrance import Cap, norm
from harness.corneal_lid import Support

LAYER = "Corneal support"
KEY = "Optical surface"


def read_eye(o, side):
    if o.data.shape_keys or [m.name for m in o.data.materials] != [
        "Globe",
        "Iris relief",
        "Pupil relief",
    ]:
        raise ValueError("Check original eye")
    v = array(o.data) @ AXES * 1000.0
    m = np.asarray(o.matrix_world)
    if not np.allclose(m[:3, :3], np.eye(3)):
        raise ValueError("Align eye axes in local space")
    offset = m[:3, 3] @ AXES * 1000.0
    t = np.empty(len(o.data.loops), dtype="i")
    o.data.loops.foreach_get("vertex_index", t)
    mat = np.empty(len(o.data.polygons), dtype="i")
    o.data.polygons.foreach_get("material_index", mat)
    cap = Cap.from_mesh(v + offset, t.reshape(-1, 3), mat + 2, side[0])
    support = Support.envelope(v + offset, cap)
    moved = v.copy()
    moved[cap.ids] = cap.surface(v + offset) - offset
    delta = moved @ cap.axes[2]
    i = int(delta.argmax())
    j = int(delta.argmin())
    axis = (moved[i] - moved[j]) / norm(moved[i] - moved[j])
    if (
        norm(moved[i] + offset - cap.center) > 1.0e-3
        or norm(axis - cap.axes[2]) > 1.0e-5
    ):
        raise ValueError("Need axial poles")
    return v, moved, cap, support, i, j


def author_eye(o, side):
    v, moved, cap, support, i, j = read_eye(o, side)
    o.shape_key_add(name="Basis", from_mix=False)
    layer = o.shape_key_add(name=KEY, from_mix=False)
    write_coords(layer.data, moved @ AXES.T * 0.001)
    layer.value = 1.0
    o["Entrance radius mm"] = cap.entrance
    o["Pupil stop mm"] = cap.opening
    o["Limbus radius mm"] = cap.radius
    o["Corneal vertex mm"] = float(moved[i, 2])
    o.data.update()
    return dict(
        front=i,
        back=j,
        apex=moved[i].tolist(),
        forward=cap.axes[2].tolist(),
        chamber=asdict(cap.chamber),
        entrance=cap.entrance,
        opening=cap.opening,
        limbus=cap.radius,
        support=asdict(support),
        moved=int(np.sum(norm(moved - v) > 0.0001)),
        peak=float(norm(moved - v).max()),
    )


def build(body, params, weight=1.0, coarse=1.5):
    """Sample the two poles of each posed optical shell in the skin object's space."""
    if LAYER in body.modifiers or not 0.0 <= weight <= 1.4 or not 0.0 <= coarse <= 1.9:
        raise ValueError("Check lid layer")
    g = Network(body, LAYER)
    obj = g.source.outputs[0]
    gain = g.knob("Travel", weight, "Lid compensation for the added corneal height.")
    pos = g.node("GeometryNodeInputPosition", 1.0, 2.8)
    size = g.node("GeometryNodeAttributeDomainSize", 1.0, 0.5)
    g.plug(obj, size.inputs[0])
    base = g.op(
        "LESS_THAN",
        size.outputs["Face Count"],
        len(body.data.polygons) * 1.5,
        2.4,
        0.4,
        "Artist cage",
    )
    margin = g.op("MULTIPLY", base, coarse, 3.8, 0.4, "Coarse plateau")
    width = g.op("MULTIPLY", base, 0.1, 3.8, -1.2, "Cage adjustment")
    width = g.op("SUBTRACT", 1.0, width, 5.0, -1.2, "Falloff radius")
    for j, (side, c) in enumerate(params.items()):
        y = 9.0 - j * 12.7
        eye = g.node(
            "GeometryNodeObjectInfo",
            0.8,
            y,
            transform_space="RELATIVE",
            label=side + " globe",
        )
        g.plug(bpy.data.objects["Eye" + side], eye.inputs["Object"])
        g.plug(False, eye.inputs["As Instance"])

        def point(key, height):
            nd = g.node(
                "GeometryNodeSampleIndex",
                2.3,
                height,
                data_type="FLOAT_VECTOR",
                domain="POINT",
                label=key,
            )
            g.plug(eye.outputs["Geometry"], nd.inputs["Geometry"])
            g.plug(pos.outputs[0], nd.inputs["Value"])
            g.plug(c[key], nd.inputs["Index"])
            return nd.outputs["Value"]

        apex = point("front", y)
        back = point("back", y - 2.7)

        def vector(op, a, b, x, at, title=""):
            nd = g.node("ShaderNodeVectorMath", x, at, operation=op, label=title)
            g.plug(a, nd.inputs[0])
            if b is not None:
                g.plug(b, nd.inputs["Scale"] if op == "SCALE" else nd.inputs[1])
            return nd.outputs["Value" if op == "DISTANCE" else "Vector"]

        axis = vector("SUBTRACT", apex, back, 4.0, y, side + " optical axis")
        direction = vector("NORMALIZE", axis, None, 5.25, y)
        d = vector("DISTANCE", pos.outputs[0], apex, 4.0, y - 2.45)
        u = g.op(
            "DIVIDE",
            d,
            c["support"]["radius"] * 0.001,
            5.4,
            y - 2.45,
            "Relative distance",
        )
        u = g.op("SUBTRACT", u, margin, 6.65, y - 2.45, "Flat near cage")
        u = g.op("MAXIMUM", u, 0.0, 7.9, y - 2.45)
        u = g.op("DIVIDE", u, width, 9.15, y - 2.45)
        q = g.op("MULTIPLY", u, u, 10.45, y - 2.45)
        k = g.op("SUBTRACT", 1.0, q, 11.7, y - 2.45)
        k = g.op("MAXIMUM", k, 0.0, 13.0, y - 2.45)
        smooth = g.op("MULTIPLY", k, k, 14.2, y - 2.45, "Smooth support")
        h = g.op("MULTIPLY", gain, c["support"]["lift"] * 0.001, 13.0, y, "Lift")
        amount = g.op("MULTIPLY", h, smooth, 15.5, y - 1.0)
        off = vector("SCALE", direction, amount, 16.75, y)
        delta = off if j == 0 else vector("ADD", delta, off, 18.0, 2.6, "Both eyes")
    surface = g.node("GeometryNodeSetPosition", 19.3, 2.0)
    g.plug(obj, surface.inputs["Geometry"])
    g.plug(delta, surface.inputs["Offset"])
    g.plug(surface.outputs["Geometry"], g.dest.inputs[0])
    g.dest.location = (20.6 * 196, 2.0 * 186)
    body.data.update()
    return g.mod


def run(master, label, weight=1.0, coarse=1.5, interior=False):
    start = monotonic()
    cfg, src, out = prepare(master, label, "corneal_surface")
    rec = read(src / "recipes.json")
    body, rig = open_file(src)
    if len(body.data.polygons) != 13378:
        raise ValueError("Wrong artist cage")
    eyes = {}
    for side in ("Left", "Right"):
        o = bpy.data.objects["Eye" + side]
        eyes[side] = author_eye(o, side)
    build(body, eyes, weight, coarse)
    if interior:
        from chamber105 import install

        install(eyes, rig)
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    out.mkdir()
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    stats = dict(
        parent=master,
        prior=cfg["sha256"],
        eyes=eyes,
        travel=weight,
        coarse=coarse,
        optical_interior=interior,
        seconds=round(monotonic() - start, 2),
    )
    write(out / "master.json", dict(cfg, sha256=digest(file), corneal_surface=stats))
    write(out / "recipes.json", dict(rec, master=label))
    print(label, stats["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--weight", type=float, default=1.0)
    cli.add_argument("--coarse", type=float, default=1.5)
    cli.add_argument("--interior", action="store_true")
    run(**vars(cli.parse_args()))
