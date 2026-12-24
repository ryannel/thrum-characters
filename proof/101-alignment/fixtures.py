"""Private, reproducible motion fixtures from a fresh CC0 human, independent of the hero.

Each case uses a new copy of the stock template. Both rest cameras are used
for the common shape. The oblique action is always excluded from fitting.
"""

from functools import lru_cache
from time import monotonic
from dataclasses import asdict
from pathlib import Path
import argparse
import numpy as np
from cache100 import verify, valid, ROOT
from target import read, write, digest
from archive101 import CACHE
from capture101 import ACTIONS, ANCHOR, ANGLES
from harness.stage import Lens
from harness.portrait_transfer import Sensor, calibrate, motion_registration
from harness.elastic import limit_operator
from harness.articulate import eyelids, seal_line, reserve, commissure
from harness.performance import basis as action_basis, solve as controls
from harness.surface_response import basis, observe, solve, bounded
from conform import islands
from base import triangles
from inspection.plane import Plane
from inspection.projection import draw
from inspection.regions import head_regions
from registered import Pair, Pose, registered, evaluate
from plates import plate
from expression import record_pair
from inspection.records import Record, contract, signature
from response import region

DEV = ("fixturea", "fixtureb")
BLIND = "fixturec"
TEMPLATE = ROOT / "templates/master.blend"


@lru_cache(maxsize=24)
def sensor(tag):
    from portraits import aligned
    from targets100 import source

    img, marks, pr = source(tag)
    return Sensor(img.shape[1::-1], marks, aligned(tag)["R"]), pr


def name(actor, k, b):
    return "_".join((actor, k, b))


def calibrations(actor, v, q):
    L = limit_operator(q, len(v))
    refs = [sensor(name(actor, ANCHOR, b)) for b in ANGLES]
    warp, cams, stats = calibrate(L @ v, [z for z, _ in refs])
    records = {}
    for cam, angle, (r, prev), fit in zip(cams, ANGLES, refs, stats):
        ref = name(actor, ANCHOR, angle)
        pitch = 1.0 / cam.focal
        series = {}
        for act in ACTIONS:
            tag = name(actor, act, angle)
            s, pr = sensor(tag)
            record = motion_registration(r, s, pitch)
            record.update(
                pitch=pitch,
                ref=ref,
                key=tag,
                sha=verify(tag)["sha"],
                parent=verify(ref)["sha"],
                view=angle,
                action=act,
            )
            series[act] = record
        records[angle] = dict(
            fit=fit,
            series=series,
            camera={k: np.asarray(p).tolist() for k, p in asdict(cam).items()},
        )
    return warp, records


def camera(row):
    return Lens(**{k: np.asarray(v) for k, v in row["camera"].items()})


def restore(raw, c, o):
    if verify(o["ref"])["sha"] != o["parent"] or verify(o["key"])["sha"] != o["sha"]:
        raise ValueError("Reference changed")
    if o["rejected"]:
        raise ValueError("Rejected camera")
    cam = camera(c)
    pitch = o["pitch"]
    v = raw["limit"]
    eye = np.array([v[ring].mean(0) for ring in raw["rings"]])
    lips = v[[474, 493]].mean(0)
    # Use the same physical extent and optical centre for both expressions.
    size = tuple(map(int, cam.size))
    center = (np.array(size) - 1) * 0.5
    # The largest centred crop common to both exposures, without padding.
    # A rejected crop stays rejected if it cannot contain a useful field.
    H = np.asarray(o["warp"])
    inv = np.linalg.inv(H[:, :2])
    off = inv @ (center - H[:, 2]) - center
    radius = np.abs(inv) @ center
    common = min(0.91, float(np.min((center - abs(off) - 1.0) / radius)))
    if common < 0.66:
        raise ValueError("Insufficient common field")
    width = 512
    plane = Plane(
        center,
        pitch,
        (width, round(width * size[1] / size[0])),
        pitch * size[0] * common / width,
    )
    tri = triangles(raw["q"])
    scene = draw(cam, plane, v, tri, np.ones(len(tri), dtype="u1"))
    zones = head_regions(scene.sample(v, tri), scene.hit >= 0, lips, eye)
    a, b = [
        registered(plane, j, m)
        for j, m in ((o["ref"], np.eye(2, 3)), (o["key"], np.array(o["warp"])))
    ]
    return Pair(
        o["action"], o["view"], o, cam, plane, zones, list(zip(a[0], b[0])), a[1], b[1]
    )


def extract(body):
    from master import AXES
    from canthus100 import shape

    keys = body.data.shape_keys.key_blocks
    base = shape(keys[0].data) @ AXES
    return base, {k.name: shape(k.data) @ AXES - base for k in keys[1:]}


def place(rig, body, warp, v, fields, eyes, level):
    from master import axes, bpy, eyes as iris, write_coords, adjust_bones, AXES

    def apply(obj, base, shapes):
        keys = obj.data.shape_keys.key_blocks
        for key in keys:
            write_coords(key.data, axes(base + shapes.get(key.name, 0.0)))
            key.value = 0.0
        write_coords(obj.data.vertices, axes(base))
        obj.data.update()

    apply(body, v, fields)
    for k in ("Teeth", "Tongue"):
        o = bpy.data.objects[k]
        base, d = extract(o)
        # Keep each dental plate rigid at rest and in the stock jaw motion.
        # This is deliberately free of the hero's arch, jaw and tongue fit.
        p = base * 1000.0
        where = np.mean(p, axis=0, keepdims=True)
        apply(o, base + warp.delta(where) * 0.001, d)
    bones = {
        b.name: np.array([b.head_local, b.tail_local]) @ AXES for b in rig.data.bones
    }
    iris(body, v, bones, eyes)
    adjust_bones(rig, bones, {k: np.eye(3) for k in bones})
    sub = body.modifiers.new("Sculpt detail", "SUBSURF")
    sub.levels = level
    sub.render_levels = max(level, 2)
    bpy.context.view_layer.update()


def build(actor, out, level):
    from master import reset_scene, bpy

    start = monotonic()
    body, rig = reset_scene()
    base, shapes = extract(body)
    q, _, _ = islands()
    if len(shapes) != 52:
        raise ValueError("Check rig")
    warp, records = calibrations(actor, base * 1000, q)
    v = warp(base * 1000) * 0.001
    # Carry offsets by the same deformation gradient in skin, preserve oral
    # mechanics as a distinct layer. Never estimate age, sex or body from pose.
    p = base * 1000
    active = p[:, 1] > warp.floor
    F = warp.gradient(p[active])
    for k, d in shapes.items():
        d[active] = np.einsum("ijk,ik->ij", F, d[active])
    v = seal_line(v, q, strength=0.97)
    eyes, charts = eyelids(v, q, shapes)
    reserve(v, q, shapes, eyes, charts, 0.00049)
    commissure(v, q, shapes)
    raw = dict(
        names=np.array(list(shapes)),
        fields=np.array(list(shapes.values())) * 1000.0,
        q=q,
        rings=np.array([charts[k][2] for k in ("Right", "Left")]),
        limit=limit_operator(q, len(v)) @ v * 1000.0,
        v=v * 1000,
    )
    place(rig, body, warp, v, shapes, eyes, level)
    body["study"] = "Private motion measurement fixture"
    body["source"] = actor
    body["assessment"] = (
        "Unapproved. Check the motion and contact ledgers before reuse."
    )
    stage = records["front"]
    cam = camera(stage)
    pitch = 1.0 / cam.focal
    r, prev = sensor(name(actor, ANCHOR, "front"))
    data = dict(raw, pitch=pitch, marks=r.marks)
    system = action_basis(data, cam)
    recipes = {}
    for act in ACTIONS:
        row = stage["series"][act]
        if row["rejected"]:
            recipes[act] = dict(controls={}, rejected=row["rejected"])
            continue
        _, pr = sensor(row["key"])
        prior = np.array([max(pr.get(k, 0.0) - prev.get(k, 0.0), 0.0) for k in shapes])
        vals = controls(
            data, cam, system, (np.array(row["marks"]) - r.marks) * pitch, prior
        )
        recipes[act] = vals
        print(actor, act, vals["measured"]["all"], vals["error"]["all"], flush=True)
    file = out / "stock.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    cfg = dict(
        actor=actor,
        template=digest(TEMPLATE),
        level=level,
        records=records,
        recipes=recipes,
        stock=digest(file),
        seconds=round(monotonic() - start, 2),
    )
    basis = out / "basis.npz"
    np.savez_compressed(
        basis, **raw, **eyes, **{k + "rings": rows for k, rows in charts.items()}
    )
    cfg["basis"] = digest(basis)
    write(out / "input.json", cfg)
    return cfg


def reopen(out, tag, cfg, level):
    from inspect_master import evaluated, bpy

    file = out / (tag + ".blend")
    if digest(file) != cfg[tag] or digest(TEMPLATE) != cfg["template"]:
        raise ValueError("Asset or rig changed")
    bpy.ops.wm.open_mainfile(filepath=str(file), load_ui=False)
    body = bpy.data.objects["Master"]
    body.modifiers["Sculpt detail"].levels = level
    keys = body.data.shape_keys.key_blocks
    for k in keys:
        k.value = 0.0
    neutral, t, r = evaluated(1)
    # Include the entire scalp, neck and jaw and both optical shells.
    keep = neutral[t, 1].max(1) > 1290.0
    return body, keys, neutral, t[keep], r[keep]


def pose(keys, recipe):
    from inspect_master import evaluated, bpy

    if not set(recipe) <= set(keys.keys()):
        raise ValueError("Missing controls")
    for k in keys[1:]:
        k.value = recipe.get(k.name, 0.0)
    bpy.context.view_layer.update()
    return evaluated(1, False)


def prepared(out, cfg):
    if digest(out / "basis.npz") != cfg["basis"]:
        raise ValueError("Check rig basis")
    with np.load(out / "basis.npz") as f:
        return dict(f)


def broad(out, cfg):
    """Fit the motion layer to one frontal camera. Keep the second blind to solving."""
    from master import bpy, axes, write_coords

    start = monotonic()
    raw = prepared(out, cfg)
    body, keys, rest, t, r = reopen(out, "stock", cfg, 0)
    L = limit_operator(raw["q"], len(raw["v"]))
    tri = triangles(raw["q"])
    anchor = raw["limit"][[474, 493]].mean(0)
    rec = {}
    table = {}
    stage = cfg["records"]["front"]
    for k, row in cfg["recipes"].items():
        if row.get("rejected"):
            continue
        point = pose(keys, row["controls"])[: len(raw["v"])].astype(float)
        free = region(raw["limit"], L @ point, anchor, raw)
        W, _ = basis(raw["limit"], free, 8.5)
        pair = restore(raw, stage, stage["series"][k])
        terms = list(
            observe(pair, tri, raw["limit"], L @ point, (L @ W).tocsr(), grid=1.6)
        )
        change, report = solve(
            W, tri, point, terms, regularity=0.55, flow_gain=2.0, depth_gain=0.35
        )
        d, guard = bounded(point, tri, change * 0.86, free, 0.34, iterations=125)
        print(k, "scaffold", round(report["peak"], 3), flush=True)
        rec[k] = dict(system=report, guard=guard)
        table[k] = d
    pose(keys, {})
    live = {}
    for k, d in table.items():
        name = "Response " + k.title()
        block = body.shape_key_add(name=name, from_mix=False)
        if block.name != name:
            raise ValueError("Duplicate response")
        write_coords(block.data, axes((raw["v"] + d) * 0.001))
        live[k] = name
    body.data.update()
    body.modifiers["Sculpt detail"].levels = cfg["level"]
    file = out / "broad.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    cfg.update(
        broad=digest(file),
        broad_seconds=round(monotonic() - start, 2),
        solver=rec,
        controls=live,
    )
    write(out / "broad.json", cfg)


def command(cfg, k, tag):
    row = cfg["recipes"][k]["controls"].copy()
    if tag != "stock" and k in cfg["controls"]:
        row[cfg["controls"][k]] = 1.0
    return row


def layers(out, cfg):
    """An absolute field per pose with a neutral remainder in the editable master."""
    from master import bpy
    from relief_nodes import attach, coordinates
    from harness.normal_relief import residual
    from harness.facial_relief import guides, shield

    start = monotonic()
    raw = prepared(out, cfg)
    base = raw["v"]
    L = limit_operator(raw["q"], len(base))
    body, keys, rest, t, r = reopen(out, "broad", cfg, 0)
    stage = cfg["records"]["front"]
    P = {
        k: pose(keys, command(cfg, k, "broad"))[: len(base)].astype(float)
        for k in cfg["controls"]
    }
    P["rest"] = rest[: len(base)].astype(float)
    body, keys, rest, t, r = reopen(out, "broad", cfg, 2)
    table = {}
    notes = {}
    for k in cfg["controls"]:
        p = pose(keys, command(cfg, k, "broad"))
        pair = restore(raw, stage, stage["series"][k])
        use = np.array([1, 2, 3, 4, 5, 7, 8], dtype="u1")[r]
        frames = [draw(pair.camera, pair.plane, z, t, use) for z in (rest, p)]
        states = [(k, 1)]
        if "rest" not in table:
            states.insert(0, ("rest", 0))
        for name, j in states:
            height, good = residual(pair, frames, state=j, weight=1.12)
            q = P[name]
            guide = guides(base, raw) * shield((L @ q) * 0.001, raw)
            uv, w = coordinates(pair.plane, pair.camera, frames[j], q, L @ q, guide)
            table[name] = (height, uv, w)
            notes[name] = dict(
                height_mm=np.percentile(height, [0, 1, 99, 100]).tolist(),
                nodes=int((w > 0.5).sum()),
            )
    pose(keys, {})
    attach(body, out, table, cfg["controls"])
    body.modifiers["Sculpt detail"].levels = cfg["level"]
    file = out / "folds.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    cfg.update(
        folds=digest(file), layer_seconds=round(monotonic() - start, 2), relief=notes
    )
    write(out / "folds.json", cfg)
    body, keys, v, t, r = reopen(out, "folds", cfg, 2)
    if np.max(abs(v - rest)) < 0.035:
        raise ValueError("Missing height")
    print(
        "reload",
        cfg["actor"],
        cfg["layer_seconds"],
        np.round(np.max(abs(v - rest)), 3),
        flush=True,
    )


def inspect(out, cfg, tag, label, level=2, split="development"):
    """Read the exact saved master. Score every camera even if registration failed."""
    from detail_probe import add
    from inspection.score import rounded

    started = monotonic()
    report = CACHE / valid(label)
    report.mkdir(exist_ok=False)
    here = Path(__file__).parent
    rules = contract(
        [
            here / f
            for f in (
                "fixtures.py",
                "registered.py",
                "expression.py",
                "detail_probe.py",
            )
        ]
        + [
            ROOT / "pipeline/inspection" / (m + ".py")
            for m in (
                "score",
                "detail",
                "projection",
                "records",
                "flow",
                "measure",
                "regions",
                "plane",
            )
        ]
    )
    body, keys, rest, t, r = reopen(out, tag, cfg, level)
    raw = prepared(out, cfg)
    book = Record(cfg["actor"], tag, cfg[tag], split, "fixture", rules)
    part = np.array([1, 2, 3, 4, 5, 7, 8], dtype="u1")[r]
    for k, row in cfg["recipes"].items():
        ctrl = command(cfg, k, tag)
        p = pose(keys, ctrl)
        cp = Pose(tag, cfg[tag], level, rest, p, t, part, ctrl, np.arange(len(p)))
        for b, c in cfg["records"].items():
            o = c["series"][k]
            case = book.case(
                k,
                b,
                dict(basis=cfg["basis"], sensor=o, camera=c["camera"], level=level),
                recipe=signature(ctrl),
                residual_mm=rounded(o["residual_px"][0] * o["pitch"]),
                fitted=(b == "front"),
            )
            if o["rejected"] or row.get("rejected"):
                book.cases[case]["rejected"] = o["rejected"] or "Missing primary driver"
                book.add(case, "registration", "camera", "rejected", "mm", coverage=0.0)
                continue
            try:
                pair = restore(raw, c, o)
            except ValueError as exc:
                if str(exc) != "Insufficient common field":
                    raise
                book.cases[case]["rejected"] = str(exc)
                book.add(case, "registration", "camera", "rejected", "mm", coverage=0.0)
                continue
            frames, m = evaluate(pair, cp)
            record_pair(book, case, pair, cp, frames, m)
            add(book, report, case, pair, cp, frames)
            path = report / (k + "_" + b + ".jpg")
            plate(pair, frames, m, cfg["actor"], tag).save(
                path, quality=95, subsampling=0
            )
            book.cases[case]["plate"] = path.name
        print(label, k, round(monotonic() - started, 2), flush=True)
    time = round(monotonic() - started, 2)
    result = book.save(report, seconds=time, level=level)
    print(label, len(book.rows), time, flush=True)
    return result


def development(
    label, level=2, actors=DEV, stages=("stock", "broad", "folds"), existing=False
):
    from history import register

    for actor in actors:
        if actor not in DEV:
            raise ValueError("Check development set")
        base = actor + valid(label)
        out = CACHE / base
        if not existing:
            out.mkdir(exist_ok=False)
            cfg = build(actor, out, level)
            broad(out, cfg)
            layers(out, cfg)
        cfg = read(out / "folds.json")
        if cfg["actor"] != actor:
            raise ValueError("Wrong identity")
        labels = []
        for tag in stages:
            key = base + valid(tag)
            inspect(out, cfg, tag, key, level)
            if labels:
                register(base + "vs" + tag, key, labels[0])
            labels.append(key)
        if len(labels) > 2:
            register(base + "local", labels[-1], labels[-2])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--actors", nargs="+", choices=DEV, default=DEV)
    cli.add_argument("--stages", nargs="+", default=("stock", "broad", "folds"))
    cli.add_argument("--existing", action="store_true")
    development(**vars(cli.parse_args()))
