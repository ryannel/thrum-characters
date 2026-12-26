"""Pack signed, neutral-relative crease displacement keyed by a pose sculpt."""

import argparse
from time import monotonic
from PIL import Image
import numpy as np
import cv2
from cache100 import valid, proof, REVIEW
from response100 import load_recipe
from target import HOME, SUBJECT, write, read, digest
from harness.stage import apply
from harness.expression_lines import estimate, contrast_lines, consensus
from sculpt_action import key
from surface100 import pack, CHART, ZERO, SPAN
from fold_layer import Network
from inspect_master import open_file, bpy
from studio import save, board
from portraits import capture

POSES = ("smile", "sad", "aa", "oo")
LABEL = "Expression lines"
RANGE = 1.6


def observation(args,name,records):
    if name in args["actions"]:return args["actions"][name]
    from face_angles import observed
    r=observed(records,name,["front"])["front"]
    if r["ref"]!=args["rest"]:raise ValueError("Check neutral portrait")
    return dict(r,source=r["sha"])

def sensors(src, detail="dermis3", gain=1.0, stretch=0.5, paired=False, actions=POSES, records="angles"):
    recipes, args, raw, cam = load_recipe(src)
    path = REVIEW / valid(detail) / (SUBJECT.home.name + ".npz")
    with np.load(path) as data:
        M = data["M"]
        pitch = float(data["pitch"])
        size = data["height"].shape[::-1]
        points = data["points"]

    def portrait(k, warp):
        U = (np.vstack([M, [0, 0, 1]]) @ np.vstack([warp, [0, 0, 1]]))[:2]
        im = proof(k)
        pts = capture(k)["marks"][:, :2] * im.size - 0.5
        return cv2.warpAffine(np.array(im), U, size, flags=cv2.INTER_CUBIC), apply(
            U, pts
        )

    rest, p = portrait(args["rest"], np.eye(2, 3))
    if np.max(abs(p - points)) > 1.0e-3:
        raise ValueError(f"Stale chart {np.max(abs(p - points))}")
    for name in actions:
        if key(name) not in recipes["actions"][name]["controls"]:raise ValueError("Missing gesture control")
        obs = observation(args,name,records)
        rgb, pts = portrait(obs["key"], np.array(obs["warp"]))
        value, stats = (contrast_lines if paired else estimate)(
            rest, rgb, p, pts, pitch, gain=gain, stretch=stretch
        )
        yield name, rgb, value, dict(stats, source=obs["source"], chart=digest(path))


def preview(x, pitch=0.156):
    dy, dx = np.gradient(x, pitch, pitch)
    y = 0.81 * dx + 0.57 * dy
    return Image.fromarray(np.uint8(np.clip(136 + 260 * y, 0, 255))).convert("RGB")


def derive(
    label, src, gain=1.0, stretch=0.5, detail="dermis3", paired=False, shared=0.0, actions=POSES, angles="angles"
):
    start = monotonic()
    out = HOME / valid(label)
    if src == label:
        raise ValueError("Choose a separate output")
    out.mkdir(exist_ok=True, parents=True)
    records = {}
    signals = {}
    rows = []
    for name, rgb, height, stats in sensors(src, detail, gain, stretch, paired, actions, angles):
        records[name] = stats
        signals[name] = height.astype("f")
        print(
            name,
            round(stats["rms_um"], 2),
            round(stats["area_mm2"], 2),
            stats["inverted"],
            flush=True,
        )
        im = preview(height)
        cells = [
            Image.fromarray(rgb),
            im,
            Image.fromarray(np.uint8(255 - np.asarray(im))),
        ]
        rows.append(
            [
                x.crop((126, 294, 1026, 1194)).resize(
                    (480, 480), Image.Resampling.LANCZOS
                )
                for x in cells
            ]
        )
    if shared:
        chart = REVIEW / valid(detail) / (SUBJECT.home.name + ".npz")
        with np.load(chart) as archive:
            pitch = float(archive["pitch"])
        bank = consensus(np.stack(list(signals.values())), pitch, shared)
        for i, k in enumerate(signals):
            signals[k] = bank[i]
            im = preview(bank[i], pitch)
            for cell, x in enumerate(
                (im, Image.fromarray(np.uint8(255 - np.asarray(im))))
            ):
                rows[i][1 + cell] = x.crop((126, 294, 1026, 1194)).resize(
                    (480, 480), Image.Resampling.LANCZOS
                )
            records[k].update(
                shared_gain=shared,
                final_area_mm2=float(np.sum(abs(bank[i]) > 0.045) * pitch**2),
            )
    path = out / "creases.npz"
    np.savez_compressed(path, **signals)
    save(
        board(
            rows,
            ["Expression", "Material relief", "Reverse slope"],
            "Expression lines    /    Rest coordinates",
        ),
        out / "sampling.jpg",
        1900,
    )
    write(
        out / "creases.json",
        dict(
            source=src,
            actions=records,
            angles=angles,
            recipes=digest(HOME / src / "recipes.json"),
            hash=digest(path),
            paired=paired,
            gain=gain,
            stretch=stretch,
            seconds=round(monotonic() - start, 3),
        ),
    )


def network(body, layers, amount):
    g = Network(body, LABEL)
    uv = g.attr(CHART, "FLOAT_VECTOR", -2)
    result = []
    for i, (name, im) in enumerate(layers.items()):
        y = -1.9 - 2.8 * i
        gain = g.knob(
            name.capitalize(), amount, "Additional signed height at full " + name
        )
        control = g.node("ShaderNodeValue", 1.3, y - 1.6, label=key(name))
        prop = control.outputs[0]
        prop.default_value = 0.0
        fc = prop.driver_add("default_value")
        driver = fc.driver
        driver.type = "AVERAGE"
        var = driver.variables.new()
        var.type = "SINGLE_PROP"
        dest = var.targets[0]
        dest.id_type = "KEY"
        dest.id = body.data.shape_keys
        dest.data_path = body.data.shape_keys.key_blocks[key(name)].path_from_id(
            "value"
        )
        trigger = g.op("MULTIPLY", prop, gain, 3.0, y - 1.5, "Pose")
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
        result.append(g.op("MULTIPLY", signed, trigger, 5, y, name))
    total = result[0]
    for i, t in enumerate(result[1:]):
        total = g.op("ADD", total, t, 6, -6.8 + 1.6 * i, "Layer sum")
    dz = g.op("MULTIPLY", total, RANGE * 0.001, 7.2, -1.8, "Metres")
    disp = g.node("ShaderNodeVectorMath", 8.6, 0, operation="SCALE")
    g.plug(g.node("GeometryNodeInputNormal", 7.5, 1.1).outputs[0], disp.inputs[0])
    g.plug(dz, disp.inputs["Scale"])
    offset = g.node("GeometryNodeSetPosition", 9.6, 2)
    g.plug(g.source.outputs["Geometry"], offset.inputs[0])
    g.plug(disp.outputs[0], offset.inputs["Offset"])
    g.plug(offset.outputs[0], g.dest.inputs[0])
    body.modifiers.active = body.modifiers["Sculpt detail"]


def install(label, signals, amount=1.0, replace=False):
    start = monotonic()
    out, src = [HOME / valid(k) for k in (label, signals)]
    info = read(src / "creases.json")
    base = HOME / valid(info["source"])
    path = src / "creases.npz"
    if (
        out == base
        or digest(base / "recipes.json") != info["recipes"]
        or digest(path) != info["hash"]
    ):
        raise ValueError("Changed inputs or duplicate master")
    if amount < 0 or amount > 2:
        raise ValueError("Gain out of range")
    out.mkdir(exist_ok=True, parents=True)
    body, rig = open_file(base)
    if (out/SUBJECT.blend).exists():raise ValueError("Choose a fresh master")
    if replace and LABEL in body.modifiers:
        existing=body.modifiers[LABEL]
        old=existing.node_group
        body.modifiers.remove(existing)
        if old is not None and not old.users:bpy.data.node_groups.remove(old)
    if LABEL in body.modifiers or not body.data.uv_layers.get(CHART):
        raise ValueError("Check existing charts")
    with np.load(path) as x:
        if set(x.files)!=set(info["actions"]):raise ValueError("Missing crease record")
        layers = {
            name: pack(out, "Act_" + name, x[name] * (SPAN / RANGE)) for name in x.files
        }
    network(body, layers, amount)
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    report = read(base / "master.json")
    report["expressive"] = dict(
        parent=report["sha256"],
        gain=amount,
        source=signals,
        hash=info["hash"],
        seconds=round(monotonic() - start, 3),
    )
    report["sha256"] = digest(file)
    write(out / "master.json", report)
    b, r = open_file(out)
    net = b.modifiers[LABEL].node_group
    drivers = net.animation_data.drivers
    if len(drivers) != len(layers):
        raise ValueError("Incomplete pose connection")
    rec = read(base / "recipes.json")
    rec["master"] = label
    write(out / "recipes.json", rec)
    print("reload", label, len(drivers), report["expressive"]["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="action", required=True)
    job = cmd.add_parser("derive")
    job.add_argument("--label", required=True)
    job.add_argument("--src", default="action6")
    job.add_argument("--actions",nargs="+",default=POSES)
    job.add_argument("--angles",default="angles")
    job.add_argument("--shared", type=float, default=0.0)
    job.add_argument("--paired", action="store_true")
    job.add_argument("--gain", type=float, default=1.0)
    job.add_argument("--stretch", type=float, default=0.5)
    job.add_argument("--detail", default="dermis3")
    job = cmd.add_parser("install")
    job.add_argument("--label", required=True)
    job.add_argument("--signals", required=True)
    job.add_argument("--replace",action="store_true")
    job.add_argument("--amount", type=float, default=1.0)
    args = vars(cli.parse_args())
    (derive if args.pop("action") == "derive" else install)(**args)
