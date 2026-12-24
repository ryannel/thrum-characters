"""Make medial lid lining follow the posed globe after detail and expressions."""

from time import monotonic
import argparse
import numpy as np
from target import read, write, digest, SUBJECT, HOME
from inspect_master import bpy, open_file
from installed import prepare
from relief_nodes import store
from response100 import load_recipe
from fold_layer import Network
from slide100 import source
from harness.socket import lining


ATTR = "Medial lining"
LAYER = "Conjunctival slide"


def contact_zone(n, quads, rows, strength, width):
    """Meridional fade and signed latitudinal support. In this template
    the medial corner is at 0. Upper and lower rims meet at 13 laterally.
    """
    if (
        len(rows) < 2
        or rows.shape[1] != 28
        or not 0 <= strength <= 1
        or not 0 < width <= 9
    ):
        raise ValueError("Check socket layout and influence")
    inside = lining(quads, rows[0])
    coef = np.array([strength, 1.0, 1.0, 1.0, 1.0, 0.88, 0.5, 0.18, 0.0])
    rad = (np.arange(28) + 14) % 28 - 14
    u = inside[: len(coef)]
    if u.shape != (len(coef), 28) or np.intersect1d(u, rows[1]).size:
        raise ValueError("Missing or broken conjunctiva")
    taper = np.exp(-0.5 * ((rad - 0.45) / width) ** 4)
    base = np.zeros((n, 3))
    base[u, 0] = taper
    base[u, 1] = coef[:, None]
    base[rows[1], 0] = taper
    base[rows[1], 1] = coef[0] * 0.15
    return base


def setup(body, params, gap, chord, until, travel=1.0, diffusion=0):
    """Shrink the air pocket. Slide along the evaluated ellipsoid as the
    pupil turns. Reduce influence before lid closure and on coarse polygons.
    """
    if (
        LAYER in body.modifiers
        or not 0 <= diffusion <= 24
        or not 0 < travel <= 1.0
        or not 0 < gap < 1
        or not 0 <= chord < 5
        or not 0.23 < until <= 1.0
    ):
        raise ValueError("Check layer and clearance settings")
    g = Network(body, LAYER)
    obj = g.source.outputs[0]
    gain = g.knob(
        "Contact",
        travel,
        "Fraction of the estimated closure. Values above one saturate.",
    )
    floor = g.knob(
        "Film in mm", gap, "Minimum residual space between points and the globe."
    )
    pair = g.node("GeometryNodeJoinGeometry", 3, 6)
    weight = 0.0
    for j, side in enumerate(["Left", "Right"]):
        eye = g.node(
            "GeometryNodeObjectInfo",
            1,
            7 - j * 2.7,
            transform_space="RELATIVE",
            label=side + " eye",
        )
        g.plug(bpy.data.objects["Eye" + side], eye.inputs["Object"])
        g.plug(False, eye.inputs["As Instance"])
        g.plug(eye.outputs["Geometry"], pair.inputs[0])
        title = ATTR + " " + side
        store(body.data.attributes, title, "FLOAT_VECTOR", params[side])
        y = -1 - j * 3
        v = g.node("ShaderNodeSeparateXYZ", 1.15, y)
        g.plug(g.attr(title, "FLOAT_VECTOR", y), v.inputs[0])
        raw = g.op("MULTIPLY", v.outputs[0], v.outputs[1], 2.35, y, "Rim falloff")
        dr = g.node("ShaderNodeValue", 2.3, y - 1.6, label=side + " opening").outputs[0]
        u = dr.driver_add("default_value").driver
        source(u, "b", body.data.shape_keys, "eyeBlink" + side)
        t = f"min(1,max(0,(b-.20)/{until-.20:.8f}))"
        u.expression = f"(1-{t})**2*(1+2*{t})"
        value = g.op("MULTIPLY", raw, dr, 3.55, y, side)
        weight = g.op("ADD", value, weight, 4.7, y, "Both eyes") if j else value
    weight = g.op("MULTIPLY", weight, gain, 5.9, -4, "Slide")
    w = g.op("MINIMUM", weight, 1.0, 7.1, -4, "Saturate")
    enable = g.op("GREATER_THAN", w, 1.0e-5, 8.35, -4, "Active vertices")
    size = g.node("GeometryNodeAttributeDomainSize", 1.3, 1)
    g.plug(obj, size.inputs[0])
    bias = g.op(
        "DIVIDE",
        len(body.data.polygons) * chord,
        size.outputs["Face Count"],
        2.5,
        1,
        "Coarse mesh allowance",
    )
    limit = g.op("ADD", bias, floor, 3.7, 1, "Gap in mm")
    limit = g.op("MULTIPLY", limit, 0.001, 4.9, 1, "Metres")
    pos = g.node("GeometryNodeInputPosition", 4.25, 4.7)
    near = g.node("GeometryNodeProximity", 5.5, 6, target_element="FACES")
    g.plug(pair.outputs[0], near.inputs["Geometry"])
    g.plug(pos.outputs[0], near.inputs["Sample Position"])
    delta = g.node(
        "ShaderNodeVectorMath", 7.0, 5.6, operation="SUBTRACT", label="Glide to surface"
    )
    g.plug(near.outputs["Position"], delta.inputs[0])
    g.plug(pos.outputs[0], delta.inputs[1])
    fraction = g.op("DIVIDE", limit, near.outputs["Distance"], 6.2, 1.4, "Residual")
    f = g.op("SUBTRACT", 1.0, fraction, 7.4, 1.4, "Travel")
    f = g.op("MAXIMUM", 0.0, f, 8.6, 1.4, "No expansion")
    f = g.op("MULTIPLY", w, f, 9.8, 1.4, "Partial contact")
    d = g.node("ShaderNodeVectorMath", 11.0, 5.6, operation="SCALE")
    g.plug(delta.outputs[0], d.inputs[0])
    g.plug(f, d.inputs["Scale"])
    move = d.outputs[0]
    if diffusion:
        # Spread the displacement, not the positions or sculpted detail.
        # With twice the spatial resolution the same diffusion length
        # takes four times as many steps.
        depth = g.op(
            "MULTIPLY",
            size.outputs["Face Count"],
            diffusion / (len(body.data.polygons) * 256.0),
            9.45,
            -2,
            "Contact footprint",
        )
        rounds = g.op("ROUND", depth, 0.0, 10.65, -2, "Dense steps")
        blur = g.node(
            "GeometryNodeBlurAttribute",
            12.35,
            5.6,
            data_type="FLOAT_VECTOR",
            label="Share travel",
        )
        g.plug(rounds, blur.inputs["Iterations"])
        g.plug(move, blur.inputs["Value"])
        g.plug(1.0, blur.inputs["Weight"])
        move = blur.outputs["Value"]
    offset = g.node("GeometryNodeSetPosition", 13.7, 6.6)
    g.plug(obj, offset.inputs[0])
    g.plug(enable, offset.inputs["Selection"])
    g.plug(move, offset.inputs["Offset"])
    g.plug(offset.outputs[0], g.dest.inputs[0])
    g.dest.location = (15.1 * 196, 6.6 * 186)
    body.data.update()


def run(master, label, strength, width, gap, chord, until, travel=1.0, diffusion=0):
    tic = monotonic()
    cfg, src, out = prepare(master, label, "conjunctiva")
    rec, opts, raw, _ = load_recipe(master)
    body, _ = open_file(src)
    params = {}
    with np.load(HOME / opts["src"] / "blink.npz") as bank:
        for side in ["Left", "Right"]:
            params[side] = contact_zone(
                len(body.data.vertices), raw["q"], bank[side + "rings"], strength, width
            )
    setup(body, params, gap, chord, until, travel, diffusion)
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    out.mkdir()
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    stats = dict(
        parent=master,
        prior=cfg["sha256"],
        strength=strength,
        width=width,
        gap=gap,
        chord=chord,
        until=until,
        travel=travel,
        diffusion=diffusion,
        seconds=round(monotonic() - tic, 2),
    )
    write(out / "master.json", dict(cfg, sha256=digest(file), conjunctiva=stats))
    write(out / "recipes.json", dict(rec, master=label))
    print(label, stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--strength", type=float, default=0.75)
    cli.add_argument("--width", type=float, default=4.8)
    cli.add_argument("--gap", type=float, default=0.014)
    cli.add_argument("--chord", type=float, default=0.42)
    cli.add_argument("--until", type=float, default=0.74)
    cli.add_argument("--travel", type=float, default=1.0)
    cli.add_argument("--diffusion", type=int, default=0)
    run(**vars(cli.parse_args()))
