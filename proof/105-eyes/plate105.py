"""Apply a shared socket build before the dome on the two stock fixtures."""

import argparse
from time import monotonic
from functools import partial
import numpy as np
from socket105 import (
    ACTORS,
    assess,
    analyze,
    install_pair,
    bpy,
    valid,
    write,
    OUT,
    checksum,
)
from master import AXES, write_coords, axes, adjust_bones
from fixtures import extract, prepared
from harness.articulate import eyelids
from harness.optics import shell
from harness.socket import adapt, lining
from harness.blink_mixture import adjustment
from harness.lid_motion import optimize, cage_guard
from slide100 import channel, source

SETTINGS = dict(
    rounds=12,
    floor=0.56,
    ceiling=1.42,
    steps=180,
    match=0.055,
    pin=0.039,
    edge=0.04,
    raise_mm=1.26,
    overlap=0.18,
    seal=3.2,
    arc=0.6,
    contact=0.035,
    hardness=280,
    dense=1.6,
    fan=14.5,
    turn=1.10,
    slip=0.0,
    envelope=0.024,
    spread=0.16,
)


def correct(body, v, fields, q, charts, eyes):
    # The stock controls differ across characters. Construct a response for
    # every local displacement, without requiring a named expression target.
    data = body.data.shape_keys
    names = []
    for side, (c, r) in eyes.items():
        rows = charts[side]
        pocket = lining(q, rows[0])
        blink = "eyeBlink" + side
        for name, d in fields.items():
            if (
                name.startswith("eyeBlink")
                or np.linalg.norm(d[rows[:6]], axis=2).max() < 0.000005
            ):
                continue
            if name.startswith("eyeLook"):
                if not name.endswith(side):
                    continue
                delta = -d
                response = "g*b*(2-b)"
            else:
                delta, _ = adjustment(v, fields[blink], d, rows, pocket, c, r, 0.32)
                response = "g*b"
            tag = "Corrective Lid " + side + " " + name
            driver = channel(body, tag, axes(v + delta))
            source(driver, "b", data, blink)
            source(driver, "g", data, name)
            driver.expression = response
            names.append(tag)
    data.update_tag()
    return names


def apply(body, rig, v, fields, eyes):
    keys = body.data.shape_keys.key_blocks
    for k in keys:
        write_coords(k.data, axes(v + fields.get(k.name, 0.0)))
        k.value = 0.0
    write_coords(body.data.vertices, axes(v))
    body.data.update()
    bones = {
        b.name: np.array([b.head_local, b.tail_local]) @ AXES for b in rig.data.bones
    }
    for side, (c, r) in eyes.items():
        key = "Eye" + side
        obj = bpy.data.objects[key]
        pts, t, region = shell(r)
        if len(pts) != len(obj.data.vertices) or len(t) != len(obj.data.polygons):
            raise ValueError("Check shell")
        faces = np.empty(t.size, "i")
        obj.data.loops.foreach_get("vertex_index", faces)
        ids = np.empty(len(region), "i")
        obj.data.polygons.foreach_get("material_index", ids)
        if not np.array_equal(faces, t.ravel()) or not np.array_equal(ids, region):
            raise ValueError("Check eye material")
        obj.location = axes(c)
        write_coords(obj.data.vertices, axes(pts))
        obj.data.update()
        bones[key] = np.stack([c, c + [0.0, 0.0, r[2]]])
    adjust_bones(rig, bones, {k: np.eye(3) for k in bones})
    bpy.context.view_layer.update()


def seed(body, rig, root, cfg):
    v, fields = extract(body)
    raw = prepared(root, cfg)
    q = raw["q"]
    if np.max(abs(v * 1000.0 - raw["v"])) > 0.0001:
        raise ValueError("Check stock scaffold")
    _, charts = eyelids(v.copy(), q, {}, False)
    eyes = {}
    for i, side in enumerate(["Right", "Left"]):
        if not np.array_equal(raw["rings"][i], charts[side][2]):
            raise ValueError("Lid order")
        o = bpy.data.objects["Eye" + side]
        center = np.array(rig.data.bones[o.name].head_local) @ AXES
        if np.max(abs(np.asarray(o.location) @ AXES - center)) > 1.0e-6:
            raise ValueError("Detached eye")
        radii = abs(np.array([p.co[:] for p in o.data.vertices]) @ AXES).max(0)
        eyes[side] = np.stack([center, radii])
    return v, fields, q, charts, eyes


def build(body, rig, root, cfg, *, out, margin, depth, refine, coupled):
    start = monotonic()
    v, fields, q, charts, eyes = seed(body, rig, root, cfg)
    stats = adapt(v, q, fields, eyes, charts, None, margin=margin, depth=depth)
    print("positioned", cfg["actor"], stats, flush=True)
    for side, (c, r) in eyes.items():
        name = "eyeBlink" + side
        if refine:
            before = fields[name] * 1000.0
            updated, logs = optimize(
                v * 1000.0, q, before, c * 1000.0, r * 1000.0, charts[side], **SETTINGS
            )
            final, history = cage_guard(
                v * 1000.0, q, before, updated, charts[side], margin=0.024
            )
            fields[name] = final * 0.001
            stats[side].update(optimizer=logs, guard=history)
            print(
                "blink",
                cfg["actor"],
                side,
                logs[-1],
                history[-1] if history else {},
                round(monotonic() - start, 2),
                flush=True,
            )
    cache = out / (cfg["actor"] + "_socket.npz")
    np.savez_compressed(
        cache, v=v, **{"d" + k: fields["eyeBlink" + k] for k in eyes}, **eyes
    )
    apply(body, rig, v, fields, eyes)
    channels = correct(body, v, fields, q, charts, eyes) if coupled else []
    body.data.update()
    bpy.context.view_layer.update()
    return dict(
        reports=stats,
        clearance=margin,
        depth=depth,
        blink=SETTINGS if refine else None,
        channels=channels,
        file=checksum(cache),
        seconds=round(monotonic() - start, 2),
    )


def run(tag, margin=0.74, depth=1.03, refine=False, coupled=False, levels=(0, 2)):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    fn = partial(
        build, out=out, margin=margin, depth=depth, refine=refine, coupled=coupled
    )
    compare_pair(out, fn, levels, tag, start)


def compare_pair(out, fn, levels, tag, start):
    record = {}
    for actor in ACTORS:
        install_pair(out, actor, fn)
        record[actor] = {}
        for level in levels:
            rows = assess(out, actor, True, level)
            report = analyze(rows)
            key = "optical" + str(level)
            record[actor][key] = dict(stats=report, rows=rows)
            print(
                actor,
                key,
                report,
                rows[0]["evaluated"],
                round(monotonic() - start, 2),
                flush=True,
            )
        write(out / (actor + "_test.json"), record[actor])
    write(out / "pair.json", dict(cast=record, seconds=round(monotonic() - start, 2)))
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--margin", type=float, default=0.74)
    cli.add_argument("--depth", type=float, default=1.03)
    cli.add_argument("--refine", action="store_true")
    cli.add_argument("--coupled", action="store_true")
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 2])
    run(**vars(cli.parse_args()))
