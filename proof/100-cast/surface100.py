"""Install independent physical crease and bump controls on an openable master.

The sole photographic connection is the chart transform. This file only reads
numeric support, inferred height and a deterministic detail prior. Stage 100.
"""

import time
import argparse
import cv2
import numpy as np
from target import SUBJECT, HOME, read, write, digest
from details import window, exposure
from inspect_master import open_file, bpy
from likeness import reload
from fold_layer import Network, register
from harness.surface import visible
from harness.dermis import smooth, scale
from harness.facial_relief import guides
from base import triangles, normals
from cache100 import REVIEW, valid, photo
from multires import array

CHART = "Facial detail"
LABEL = "Facial creases"
BUMP = "Microrelief"
ZERO = 32768 / 65535.0
SPAN = 0.36  # mm, signed


def pack(out, name, value):
    p = out / (name + ".png")
    if np.abs(value).max() > SPAN * 0.499:
        raise ValueError(f"Height out of range {name}")
    data = np.uint16(np.rint(value * (65535 / SPAN) + 32768))
    if not cv2.imwrite(str(p), data) or not np.array_equal(
        data, cv2.imread(str(p), -1)
    ):
        raise ValueError("Check 16-bit heights")
    im = bpy.data.images.load(str(p), check_existing=False)
    im.name = "Material · " + name
    im.colorspace_settings.name = "Non-Color"
    im.pack()
    if not im.packed_file:
        raise ValueError("Missing embedded map")
    return im


def register_pixels(source, measurement, lenses="aural", rings=False):
    v, q = register(source)
    z = reload(v, HOME / lenses)["front"]
    s, offset = z.fitted()
    r, p, depth, weight = visible(
        s.view, s.cam, v + offset, normals(v, q), triangles(q)
    )
    box = window("front")["box"]
    if rings:
        from guides import traces
        from lip_rings import BOOTH
        from harness.dermis import labial_chart

        p = labial_chart(p, {k: t.xy for k, t in traces()[0].items()}, BOOTH)
    native = (p + 0.5) * (box[2:] - box[:2]) / s.view.size + box[:2] - 0.5
    M = measurement["M"]
    uv = (native @ M[:, :2].T + M[:, 2] + 0.5) / measurement["height"].shape[::-1]
    uv[:, 1] = 1 - uv[:, 1]
    # Keep topology around the wet lips, inner nose and eye contacts intact.
    # Only exterior cells receive the camera UV set.
    visible_cell = (weight[q].mean(1) > 0.25) & (v[q, 1].mean(1) > v[747, 1] - 0.02)
    with np.load(source / "blink.npz") as eyes:
        protected = guides(v, eyes)
    if rings:
        for index in BOOTH:
            protected[index[3]] = 1.0
        with np.load(source / "blink.npz") as eyes:
            for a in ("Left", "Right"):
                protected[eyes[a + "rings"][4:7]] = 1.0
    enabled = (protected[q].mean(1) > 0.15) & visible_cell
    result = uv[q]
    result[~enabled] = (0.0001, 0.0001)
    if not enabled.any() or not np.isfinite(result).all():
        raise ValueError("Invalid measured material coordinates")
    return result, q, int(enabled.sum())


def chart(body, uv, q):
    mesh = body.data
    original = mesh.uv_layers.active
    if CHART in mesh.uv_layers:
        raise ValueError("Already has facial detail")
    index = np.empty(len(mesh.loops), "i")
    mesh.loops.foreach_get("vertex_index", index)
    if not np.array_equal(index, q.ravel()):
        raise ValueError("Changed original topology")
    layer = mesh.uv_layers.new(name=CHART, do_init=False)
    layer.uv.foreach_set("vector", np.ascontiguousarray(uv, dtype="f").ravel())
    mesh.uv_layers.active = original
    original.active_render = True
    mesh.update()


def sculpt(body, layers):
    g = Network(body, LABEL)
    uv = g.attr(CHART, "FLOAT_VECTOR", -2)
    result = []
    for i, (name, weight, desc, im) in enumerate(layers):
        gain = g.knob(name, weight, desc)
        y = -1.9 - 2.7 * i
        tex = g.node(
            "GeometryNodeImageTexture",
            1.3,
            y,
            interpolation="Linear",
            extension="EXTEND",
        )
        tex.inputs["Image"].default_value = im
        g.plug(uv, tex.inputs["Vector"])
        corner = g.node(
            "GeometryNodeFieldOnDomain", 2.5, y, domain="CORNER", data_type="FLOAT"
        )
        g.plug(tex.outputs["Color"], corner.inputs[0])
        signed = g.op("SUBTRACT", corner.outputs[0], ZERO, 3.8, y, "Signed height")
        result.append(g.op("MULTIPLY", signed, gain, 5, y, name))
    total = g.op("ADD", *result, 6, -1.8, "Height")
    amplitude = g.op("MULTIPLY", total, SPAN * 0.001, 7.2, -1.8, "Metres")
    disp = g.node("ShaderNodeVectorMath", 8.6, 0, operation="SCALE")
    g.plug(g.node("GeometryNodeInputNormal", 7.5, 1.1).outputs[0], disp.inputs[0])
    g.plug(amplitude, disp.inputs["Scale"])
    offset = g.node("GeometryNodeSetPosition", 9.6, 2)
    g.plug(g.source.outputs["Geometry"], offset.inputs[0])
    g.plug(disp.outputs[0], offset.inputs["Offset"])
    g.plug(offset.outputs[0], g.dest.inputs[0])
    body.modifiers.active = body.modifiers["Sculpt detail"]


def bumps(layers):
    clay = bpy.data.materials["Clay"]
    tree = clay.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    if shader.inputs["Normal"].is_linked:
        raise ValueError("An existing normal would be disconnected")

    def add(kind, x, y):
        node = tree.nodes.new(kind)
        node.location = shader.location.x + x * 235, shader.location.y + y * 240
        return node

    uv = add("ShaderNodeUVMap", -6, -1)
    uv.uv_map = CHART
    parts = []
    for i, (im, amount, title) in enumerate(layers):
        tex = add("ShaderNodeTexImage", -5, -2 * i)
        tex.image = im
        tex.interpolation = "Linear"
        tex.extension = "EXTEND"
        tree.links.new(uv.outputs[0], tex.inputs["Vector"])
        amp = add("ShaderNodeMath", -3.45, -2 * i)
        amp.operation = "MULTIPLY"
        amp.label = title
        amp.name = title
        tree.links.new(tex.outputs["Color"], amp.inputs[0])
        amp.inputs[1].default_value = amount
        parts.append(amp.outputs[0])
    combine = add("ShaderNodeMath", -2.4, -1)
    combine.operation = "ADD"
    for idx, part in enumerate(parts):
        tree.links.new(part, combine.inputs[idx])
    bump = add("ShaderNodeBump", -1.27, -1)
    bump.name = bump.label = BUMP
    bump.inputs["Strength"].default_value = 1
    bump.inputs["Distance"].default_value = SPAN * 0.001
    tree.links.new(combine.outputs[0], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])


def maps(d, cut):
    pitch = float(d["pitch"])
    if not (0.08 < pitch < 0.29 and 0.12 < cut < 0.7):
        raise ValueError("Check measurement units")
    parts = []
    for k in ("height", "inferred"):
        a = d[k].astype("f")
        low = smooth(a, cut / pitch)
        parts.append((low, a - low))
    return parts


def evaluate(body, level):
    bpy.context.scene.frame_set(1)
    body.modifiers["Sculpt detail"].levels = level
    graph = bpy.context.evaluated_depsgraph_get()

    def positions():
        bpy.context.view_layer.update()
        graph.update()
        return array(body.evaluated_get(graph).data)

    v = positions()
    body.modifiers[LABEL].show_viewport = False
    w = positions()
    delta = np.linalg.norm(v - w, axis=1) * 1e3
    body.modifiers[LABEL].show_viewport = True
    changed = delta > 0.0002
    if not changed.any() or not np.isfinite(delta).all() or delta.max() > 0.25:
        raise ValueError("Facial relief empty or out of scale")
    if w[changed, 2].min() < 1.4:
        raise ValueError("Relief outside face")
    return dict(
        level=level,
        affected=int(changed.sum()),
        mm=np.percentile(delta[changed], [50, 90, 99, 100]).tolist(),
    )


def run(
    label,
    master,
    source,
    detail,
    paired=1.0,
    prior=1.0,
    pores=0.80,
    cut=0.265,
    rings=False,
):
    t0 = time.monotonic()
    out, base, src = [HOME / valid(s) for s in (label, master, source)]
    if out in (base, src) or not all(0 <= x <= 2 for x in (paired, prior, pores)):
        raise ValueError("Use a new label and valid control values")
    spec = REVIEW / valid(detail)
    selection = read(HOME / "selection.json")
    key = valid(selection["id"])
    path = spec / (key + ".npz")
    receipt = read(spec / "current.json")[key]
    if digest(path) != receipt["arrays"]:
        raise ValueError("Check height map provenance")
    frontal = exposure(read(HOME / "lock.json"), "front")["job"]
    if receipt["parent"] != [
        digest(photo(frontal)),
        digest(photo(selection["portraits"]["design"])),
    ]:
        raise ValueError("Portrait registration changed")
    with np.load(path, allow_pickle=False) as b:
        d = dict(b)
    uv, q, cells = register_pixels(src, d, rings=rings)
    geometry = maps(d, cut)
    hi = paired * geometry[0][1] + prior * geometry[1][1]
    out.mkdir(exist_ok=True, parents=True)
    body, rig = open_file(base)
    chart(body, uv, q)
    sculpt(
        body,
        [
            (
                "Supported",
                paired,
                "Repeated crease positions. Depth is estimated.",
                pack(out, "repeated", geometry[0][0]),
            ),
            (
                "Prior",
                prior,
                "Original portrait and estimated lip fold depth.",
                pack(out, "estimated", geometry[1][0]),
            ),
        ],
    )
    bumps(
        [
            (
                pack(out, "residual", scale(hi, d["pores"].shape[::-1])),
                1.0,
                "Fine creases",
            ),
            (pack(out, "pore", d["pores"]), pores, "Pore relief"),
        ]
    )
    bpy.data.texts["Read me"].write(
        "\n\nFacial creases controls the geometry. Supported follows repeated grooves in two registered portraits. Prior follows estimated lines including lip creases. The Clay material has Fine creases and Pore relief multipliers for sub-vertex detail. All heights are inferred and packed. Zero both geometry controls and both material multipliers for plain clay.\n"
    )
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    report = read(base / "master.json")
    report["detail"] = dict(
        parent=report["sha256"],
        source=source,
        master=master,
        registration=digest(path),
        maps={
            k: digest(out / (k + ".png"))
            for k in ["pore", "estimated", "repeated", "residual"]
        },
        controls=[paired, prior, pores],
        cut=cut,
        cells=cells,
        rings=rings,
    )
    report["sha256"] = digest(file)
    write(out / "master.json", report)
    b, _ = open_file(out)
    if (
        sum(
            1
            for im in bpy.data.images
            if im.name.startswith("Material · ") and im.packed_file
        )
        != 4
    ):
        raise ValueError("Missing packed maps on reload")
    item = evaluate(b, 4)
    item.update(seconds=round(time.monotonic() - t0, 3))
    write(out / "detail.json", item)
    print(cells, item, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--rings", action="store_true")
    cli.add_argument("--master", default="testedd")
    cli.add_argument("--source", default="balanced")
    cli.add_argument("--detail", default="dermis2")
    for k, v in (("paired", 1.0), ("prior", 1.0), ("pores", 0.80), ("cut", 0.265)):
        cli.add_argument("--" + k, type=float, default=v)
    run(**vars(cli.parse_args()))
