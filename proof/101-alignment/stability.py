"""Identify skin contacts by parent quad and validate local corrections on reload."""

import argparse
from time import monotonic
import numpy as np
from resolution import Evaluator
from installed import prepare
from target import read, write, digest, SUBJECT
from inspect_master import open_file, bpy
from conform import islands
from canthus100 import shape
from master import axes, write_coords
from slide100 import channel, source
from inspection.contacts import Contacts, classify
from harness.fold_clearance import lower_relief, relax_motion, local_parting


def hits(report):
    return [s for c in report["paths"].values() for s in c["sites"].values()]


def parents(report):
    return sorted({i for s in hits(report) for i in s["parents"]})


def affected(x, k, level):
    if x.level != level:
        x.select(level)
    details, p, t = x.evaluate(x.states[k])
    print(
        k,
        level,
        [c["count"] for c in details["paths"].values()],
        parents(details),
        flush=True,
    )
    return details, p, t


def modify(body, signal, d):
    keys = body.data.shape_keys
    base = shape(keys.key_blocks[0].data)
    name = "Corrective stability " + signal
    coords = base + axes(0.001 * d)
    if name not in keys.key_blocks:
        dr = channel(body, name, coords)
        source(dr, "a", keys, signal)
        dr.expression = "a"
    else:
        write_coords(keys.key_blocks[name].data, coords)
    keys.update_tag()
    body.data.update()


def coat(body, name, new):
    body.data.attributes[name].data.foreach_set("value", new)
    body.data.update()


def closure(x, edits):
    info, p, t = affected(x, "blink", 0)
    if not hits(info):
        return {}
    if not all(
        r in ("outer_eye.L", "outer_eye.R")
        for site in hits(info)
        for r in site["regions"]
    ):
        raise ValueError("Check globe or inner lid separately")
    idx = x.mapping["Master"][0]
    groups = {}
    for layout in [t, x.tri]:
        with Contacts(p, layout) as tree:
            bad, _ = classify(x.part, tree.pairs(p))
        for pair in bad:
            regions = x.zones[x.parent[pair]]
            if regions[0] != regions[1]:
                raise ValueError("Unexpected sides")
            groups.setdefault(regions[0], []).append(layout[pair])
    stats = {}
    for zone, group in groups.items():
        name = "eyeBlink" + ("Right" if zone.endswith(".R") else "Left")
        if x.states["blink"][name] != 1.0:
            raise ValueError("Need full closure")
        d = local_parting(
            p,
            np.vstack(group),
            np.arange(len(group) * 2).reshape(-1, 2),
            idx,
            len(x.keys[0].data),
        )
        modify(x.body, name, d)
        edits[name] = d
        stats[name] = dict(
            max_mm=float(np.linalg.norm(d, axis=1).max()), parents=parents(info)
        )
    if hits(affected(x, "blink", 0)[0]):
        raise ValueError("Canthus correction failed")
    return stats


def broad(body, faces, q, loops=20):
    from relief_nodes import store
    from harness.fold_clearance import falloff

    w, W = falloff(q, faces)
    # Pad the core by one ring. Level interpolation blends its boundary.
    mask = np.minimum(w / 0.35, 1.0).astype("f")
    key = "Measured folds safe direction"
    store(body.data.attributes, key, "FLOAT", mask)
    g = body.modifiers["Measured folds"].node_group
    n = g.nodes
    normal = next(node for node in n if node.bl_idname == "GeometryNodeInputNormal")
    end = normal.outputs[0].links[0].to_socket

    def add(t, title, x, y, **kw):
        node = n.new(t)
        node.location = (x * 196.0, y * 176.0)
        node.label = title
        for k, v in kw.items():
            setattr(node, k, v)
        return node

    size = add(
        "GeometryNodeAttributeDomainSize", "Surface density", 3, 5, component="MESH"
    )
    g.links.new(
        next(node for node in n if node.bl_idname == "NodeGroupInput").outputs[
            "Geometry"
        ],
        size.inputs[0],
    )
    count = add("ShaderNodeMath", "Scale to subdivision", 4.35, 5, operation="MULTIPLY")
    count.inputs[1].default_value = loops / (256.0 * len(q))
    g.links.new(size.outputs["Face Count"], count.inputs[0])
    rounds = add("ShaderNodeMath", "Diffusion steps", 5.5, 5, operation="ROUND")
    g.links.new(count.outputs[0], rounds.inputs[0])
    d = add("GeometryNodeBlurAttribute", "Local normal", 7, 5, data_type="FLOAT_VECTOR")
    g.links.new(rounds.outputs[0], d.inputs["Iterations"])
    g.links.new(normal.outputs[0], d.inputs["Value"])
    blend = add("ShaderNodeMix", "Stabilize direction", 10, 5, data_type="VECTOR")
    attr = add(
        "GeometryNodeInputNamedAttribute", "Contact patch", 8, 3, data_type="FLOAT"
    )
    attr.inputs["Name"].default_value = key
    g.links.new(attr.outputs["Attribute"], blend.inputs[0])
    g.links.new(normal.outputs[0], blend.inputs[4])
    g.links.new(d.outputs["Value"], blend.inputs[5])
    s = add("ShaderNodeVectorMath", "Unit direction", 11.3, 5, operation="NORMALIZE")
    g.links.new(blend.outputs[1], s.inputs[0])
    g.links.new(s.outputs[0], end)
    body.data.update()
    return int(np.sum(mask > 0))


def lining(x, k, signal, edits, damp):
    info, p, t = affected(x, k, 1)
    faces = parents(info)
    if not faces:
        return {}
    if -1 in faces or not np.all(islands()[2][faces] == 1):
        raise ValueError("Check the surrounding skin and teeth")
    x.select(0)
    idx = x.mapping["Master"][0]
    motion = (x.frame(x.states[k])[0] - x.neutral)[: len(idx)]
    if damp:
        disp = relax_motion(x.q, faces, idx, motion)
    else:
        from harness.fold_clearance import recover_tangent

        rest = x.neutral[: len(idx)]
        disp = recover_tangent(x.q, faces, idx, rest, rest + motion)
    for blend in ([0.35, 0.58, 0.86, 1.0] if damp else [0.32, 0.44, 0.55]):
        d = disp * blend
        radius = float(np.linalg.norm(d, axis=1).max())
        if radius > 1.3:
            break
        modify(x.body, signal, d)
        report, p, _ = affected(x, k, 1)
        if not hits(report):
            if not damp:
                from inspection.dynamics import stretch

                ids = x.tri[np.isin(x.parent, faces)]
                if stretch(x.neutral, p, ids)[:, 0].min() < 0.15:
                    continue
            edits[signal] = d
            return dict(blend=blend, max_mm=radius, parents=faces)
    raise ValueError("Lining correction failed")


def relief(x, k, gains, direction):
    name = "Measured folds " + k + " gain"
    detail = x.body.modifiers.get("Measured folds")
    rounds = []
    for _ in range(5):
        bad = set()
        for level in range(3, x.mod.total_levels + 1):
            info, _, _ = affected(x, k, level)
            if not hits(info):
                continue
            if (
                not detail
                or not detail.show_viewport
                or name not in x.body.data.attributes
                or -1 in parents(info)
            ):
                raise ValueError("No matching wrinkle field")
            try:
                detail.show_viewport = False
                test, _, _ = x.evaluate(x.states[k])
                if hits(test):
                    raise ValueError("Crossings survive without measured relief")
            finally:
                detail.show_viewport = True
                bpy.context.view_layer.update()
            bad.update(parents(info))
        if not bad:
            if rounds:
                gains[name] = (mult * raw).astype("f")
                return dict(
                    rounds=rounds,
                    minimum=float(mult.min()),
                    active=int(np.sum(raw > 0)),
                    changed=int(np.sum((mult < 1) & (raw > 0))),
                )
            return {}
        if direction is not None:
            if direction:
                raise ValueError("Direction correction insufficient")
            direction.extend(sorted(bad))
            broad(x.body, direction, x.q)
            continue
        if not rounds:
            raw = np.empty(len(x.keys[0].data), "f")
            x.body.data.attributes[name].data.foreach_get("value", raw)
            mult = np.ones_like(raw)
        rounds.append(sorted(bad))
        mult = lower_relief(x.q, sorted(bad), mult)
        if mult.min() < 0.25 or not np.any((mult < 1) & (raw > 0)):
            raise ValueError("Excessive relief loss or no overlap")
        coat(x.body, name, (raw * mult).astype("f"))
    raise ValueError("Fine contact persists")


def run(master, label, actions, damp=False):
    start = monotonic()
    cfg, src, out = prepare(master, label, "stability")
    x = Evaluator(master)
    x.select(0)
    stats = dict(parent=master, prior=x.sha, actions={})
    edits = {}
    gains = {}
    direction = None if damp else []
    if not actions or len(set(actions)) != len(actions):
        raise ValueError("Check action names")
    if any(n.startswith("Corrective stability ") for n in x.codes):
        raise ValueError("Use source before correction")
    if "blink" in actions:
        stats["actions"]["blink"] = closure(x, edits)
    for k in actions:
        if k == "blink":
            continue
        signal = "Detail " + k.title()
        if x.states[k].get(signal) != 1.0 or any(
            row.get(signal) for key, row in x.states.items() if key != k
        ):
            raise ValueError("Need a dedicated driver")
        stats["actions"][k] = dict(
            lining=lining(x, k, signal, edits, damp),
            relief=relief(x, k, gains, direction),
        )
    stats.update(damp=damp, direction=direction)
    if not edits and not gains and not direction:
        print("No endpoint edits needed")
        x.close()
        return
    x.select(0)
    reference = {k: x.frame(x.states[k])[0] for k in ["rest", *actions]}
    x.close()
    body, rig = open_file(src)
    for signal, d in edits.items():
        modify(body, signal, d)
    if direction:
        broad(body, direction, x.q)
    for name, g in gains.items():
        coat(body, name, g)
    bpy.context.view_layer.update()
    out.mkdir()
    bpy.context.preferences.filepaths.save_version = 0
    file = out / SUBJECT.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    sha = digest(file)
    write(out / "master.json", dict(sha256=sha, status="pending validation"))
    write(out / "recipes.json", dict(read(src / "recipes.json"), master=label))
    x = Evaluator(label)
    worst = 0.0
    failures = []
    for l in range(x.mod.total_levels + 1):
        x.select(l)
        for k in reference:
            info, p, _ = affected(x, k, l)
            if hits(info):
                failures.append((l, k))
            if l == 0:
                worst = max(worst, float(np.max(np.abs(p - reference[k]))))
    x.close()
    if failures or worst > 0.002:
        raise ValueError(("Audit failed", failures, worst))
    stats.update(seconds=round(monotonic() - start, 2), reload_error_mm=worst)
    write(out / "master.json", dict(cfg, sha256=sha, stability=stats))
    print(label, stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--actions", nargs="+", default=["blink", "smile"])
    cli.add_argument(
        "--damp",
        action="store_true",
        help="Reproduce attenuation and motion smoothing baseline",
    )
    run(**vars(cli.parse_args()))
