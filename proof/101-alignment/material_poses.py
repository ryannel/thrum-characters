"""Integrate measured motion in one shared skin chart and pack an editable copy."""

from time import monotonic
import argparse
import numpy as np
from archive101 import CACHE
from target import read, write, digest, HOME, SUBJECT
from cache100 import valid
from harness.facial_relief import guides, shield
from harness.material_relief import chart, Material, refine, SIZE
from relief_nodes import attach, store
from inspect_master import evaluated, bpy
from interior import components


def material(body, raw, rest, tri, part):
    seam = raw["limit"][[474, 493]].mean(0)
    span = float(np.linalg.norm(raw["Left"][0] - raw["Right"][0]) * 1000.0)
    uv, gate = chart(raw["v"], seam, span)
    gate *= guides(raw["limit"], raw) * shield(raw["limit"] * 0.001, raw)
    store(body.data.attributes, "StudyPosition", "FLOAT_VECTOR", uv)
    store(body.data.attributes, "StudyCoverage", "FLOAT", gate)
    body.data.update()
    xyz = evaluated(1, False)
    if np.max(abs(xyz + raw.get("shift", 0.0) - rest)) > 0.001:
        raise ValueError("Unexpected change at rest")
    mesh = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    data = np.zeros((len(rest), 3), "f")
    gain = np.zeros(len(rest), "f")
    n = len(mesh.vertices)
    mesh.attributes["StudyPosition"].data.foreach_get("vector", data[:n].ravel())
    mesh.attributes["StudyCoverage"].data.foreach_get("value", gain[:n])
    field = Material.from_mesh(data, gain, rest, tri, part, seam)
    return field, uv, gate


def derive(body, raw, rest, t, r, receipts, func, obs, mode, **opts):
    """Prepare a separate material height map for each driven pose."""
    part = np.array([1, 2, 3, 4, 5, 7, 8], dtype="u1")[r]
    mat, uv, gate = material(body, raw, rest, t, part)
    table = {}
    history = {}
    for k in ["rest", *receipts]:
        if k == "rest" and mode == "change":
            table[k] = (np.zeros(SIZE[::-1], dtype="f"), uv, gate)
            continue
        p = rest if k == "rest" else func(k)
        pairs = obs(k if k != "rest" else next(iter(receipts)))
        if mode == "absolute" and k == "rest":
            from dataclasses import replace

            pairs = [
                replace(x, reference=[(u, u) for u, v in x.reference]) for x in pairs
            ]
        h, z = refine(
            mat, t, part, rest, p, pairs, mode=None if mode == "change" else 1, **opts
        )
        table[k] = (h, uv, gate)
        history[k] = dict(
            steps=z, cameras={q.bearing: [q.row["sha"], q.row["parent"]] for q in pairs}
        )
        print(k, z[-1], flush=True)
    return table, history


def check_change(before, after, faces, tags):
    if before.shape != after.shape or not np.isfinite(after).all():
        raise ValueError("Topology or missing output")
    length = np.linalg.norm(after - before, axis=1)
    hit, _ = components(after, faces, tags)
    return dict(
        peak_mm=float(length.max()), sites=int((length > 0.012).sum()), contacts=hit
    )


def hero(master, label, actions, views=None, level=2, width=722, **opts):
    from installed import prepare
    from perform import change, setup
    from registered import pairs
    from inspect_master import open_file
    from response100 import load_recipe

    tick = monotonic()
    cfg, src, out = prepare(master, label, "skin_signal")
    rec, option, raw, _ = load_recipe(master)
    shift = np.array([0.0, float(raw["ground"]), 0.0])
    with np.load(HOME / option["src"] / "blink.npz") as a:
        raw = dict(raw, **dict(a), shift=shift)
    keys, _, rest, t, r = setup(src, level)
    body = bpy.data.objects["Master"]
    controls = {k: "Detail " + k.title() for k in actions}
    for k, name in controls.items():
        if rec["actions"][k]["controls"].get(name) != 1.0:
            raise ValueError("Unbound pose")

    def obs(k):
        return list(pairs(k, angles=views, width=width))

    targets = {}

    def point(k):
        p = change(keys, rec["actions"][k]["controls"])
        targets[k] = p.copy()
        return p + shift

    table, history = derive(
        body, raw, rest + shift, t, r, controls, point, obs, "change", **opts
    )
    body, _ = open_file(src)
    out.mkdir()
    attach(body, out, table, controls, label="Measured folds")
    bpy.context.preferences.filepaths.save_version = 0
    file = out / SUBJECT.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    sha = digest(file)
    write(out / "master.json", dict(sha256=sha, status="awaiting reload"))
    write(out / "recipes.json", dict(rec, master=label))
    keys, _, again, faces, tags = setup(out, level)
    if np.max(abs(again - rest)) > 0.001 or not np.array_equal(faces, t):
        raise ValueError("Changed neutral")
    for k in controls:
        q = change(keys, rec["actions"][k]["controls"])
        stats = check_change(targets[k], q, faces, tags)
        history[k]["reloaded"] = stats
        print("reload", k, stats, flush=True)
        if stats["peak_mm"] < 0.02 or stats["contacts"]:
            raise ValueError("Check geometry")
    sec = round(monotonic() - tick, 2)
    write(
        out / "master.json",
        dict(
            cfg,
            skin_signal=dict(
                parent=master,
                prior=cfg["sha256"],
                motions=history,
                level=level,
                width=width,
                seconds=sec,
                options=opts,
            ),
            sha256=sha,
        ),
    )
    print(label, sec, flush=True)


def fixtures(folder, tag="integrated", level=2, **opts):
    from fixtures import prepared, reopen, restore, command, pose

    tick = monotonic()
    out = CACHE / valid(folder)
    cfg = read(out / "folds.json")
    file = out / (valid(tag) + ".blend")
    if file.exists():
        raise FileExistsError("Use a new label")
    raw = prepared(out, cfg)
    body, keys, rest, t, r = reopen(out, "broad", cfg, level)
    base = {"rest": rest}

    def point(k):
        p = pose(keys, command(cfg, k, "broad"))
        base[k] = p
        return p

    def obs(k):
        c = cfg["records"]["front"]
        return [restore(raw, c, c["series"][k])]

    table, history = derive(
        body, raw, rest, t, r, cfg["controls"], point, obs, "absolute", **opts
    )
    body, keys, rest, t, r = reopen(out, "broad", cfg, level)
    textures = out / valid(tag)
    textures.mkdir()
    attach(body, textures, table, cfg["controls"], label="Measured folds")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    cfg[tag] = digest(file)
    body, keys, v, t, r = reopen(out, tag, cfg, level)
    for k in base:
        p = v if k == "rest" else pose(keys, command(cfg, k, tag))
        history[k]["reloaded"] = check_change(base[k], p, t, r)
    sec = round(monotonic() - tick, 2)
    cfg["signal"] = dict(seconds=sec, level=level, options=opts, states=history)
    write(out / (tag + ".json"), cfg)
    print(tag, sec, flush=True)
    return cfg


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument(
        "--fixture",
        action="store_true",
        help="Development folder and new signal tag in place of master and output label",
    )
    cli.add_argument("--actions", nargs="+", default=["smile", "sad", "aa", "oo"])
    cli.add_argument("--views", nargs="+")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--width", type=int, default=722)
    cli.add_argument("--loops", type=int, default=3)
    cli.add_argument("--gain", type=float, default=1.18)
    cli.add_argument("--bound", type=float, default=0.58)
    opt = vars(cli.parse_args())
    if opt.pop("fixture"):
        from fixtures import DEV, inspect
        from history import register

        base = valid(opt["master"])
        tag = valid(opt["label"])
        if read(CACHE / base / "input.json")["actor"] not in DEV:
            cli.error("Use a development fixture")
        cfg = fixtures(
            base,
            tag,
            level=opt["level"],
            loops=opt["loops"],
            gain=opt["gain"],
            bound=opt["bound"],
        )
        inspect(CACHE / base, cfg, tag, base + tag, level=opt["level"])
        register(base + "vs" + tag, base + tag, base + "folds")
    else:
        hero(**opt)
