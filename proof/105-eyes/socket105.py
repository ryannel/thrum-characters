"""Cross the same optical installation with two independent stock development heads."""

import argparse
from time import monotonic
import numpy as np
from cast105 import ACTORS, IMG, read, valid, write, OUT, checksum
from master105 import author_eye, build, bpy
from chamber105 import install
from fixtures import reopen
from inspect_master import evaluated
from film105 import alignment
from gaze_matrix import aim, state, centers, pivots, residual, apertures
from inspection.contacts import Contacts, classify, by_type


def source(actor):
    if actor not in ACTORS:
        raise ValueError("Check development split")
    root = IMG / (actor + "dev1")
    cfg = read(root / "input.json")
    if cfg["actor"] != actor:
        raise ValueError("Wrong dev fixture")
    return root, cfg


def install_pair(out, actor, prepare=None):
    root, cfg = source(actor)
    body, *_ = reopen(root, "stock", cfg, 2)
    rig = bpy.data.objects["Deformation"]
    notes = prepare(body, rig, root, cfg) if prepare else None
    eyes = {
        side: author_eye(bpy.data.objects["Eye" + side], side)
        for side in ("Left", "Right")
    }
    build(body, eyes, coarse=notes.get("coarse", 1.5) if notes else 1.5)
    install(eyes, rig)
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    target = out / (actor + ".blend")
    if target.exists():
        raise FileExistsError(target)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(target), compress=True)
    pack = dict(
        prior=cfg["stock"],
        preparation=notes,
        input=checksum(root / "input.json"),
        file=checksum(target),
        eyes=eyes,
    )
    write(out / (actor + ".json"), pack)


def opened(out, actor, after, level):
    root, cfg = source(actor)
    if after:
        doc = read(out / (actor + ".json"))
        if doc["prior"] != cfg["stock"] or doc["input"] != checksum(
            root / "input.json"
        ):
            raise ValueError("Check original fixture")
        path = out / (actor + ".blend")
        if checksum(path) != doc["file"]:
            raise ValueError("Optical installation changed")
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
        if "aperture" in doc:
            book = doc["aperture"]["controls"]
            if set(book) != {"neutral", *cfg["recipes"]}:
                raise ValueError("Check aperture recipe")
            cfg["rest"] = book["neutral"]
            for name in cfg["recipes"]:
                cfg["recipes"][name]["controls"] = book[name]
    else:
        reopen(root, "stock", cfg, level)
    body = bpy.data.objects["Master"]
    rig = bpy.data.objects["Deformation"]
    body.modifiers["Sculpt detail"].levels = level
    keys = body.data.shape_keys.key_blocks
    for key in keys:
        if not key.name.startswith("Corrective "):
            key.value = 0.0
    aim(rig, {})
    bpy.context.view_layer.update()
    return cfg, body, rig, keys


def variations(cfg):
    for act in ["rest", "smile", "brow", "aa"]:
        preset = (
            cfg.get("rest", {}) if act == "rest" else cfg["recipes"][act]["controls"]
        )
        if act != "rest" and (not preset or cfg["recipes"][act].get("rejected")):
            continue
        for yaw, pitch in [(0, 0), (-15, 10), (15, -10)]:
            for blink in [0.0, 0.6, 0.9, 1.0]:
                yield act, yaw, pitch, blink, state(preset, yaw, pitch, blink)


def setpose(rig, keys, ctrl):
    if set(ctrl) - set(keys.keys()):
        raise ValueError("Check action names")
    rotations = aim(rig, ctrl)
    for k in keys[1:]:
        if not k.name.startswith("Corrective "):
            k.value = ctrl.get(k.name, 0.0)
    bpy.context.view_layer.update()
    return rotations


def assess(out, actor, after, level, poses=variations):
    cfg, body, rig, keys = opened(out, actor, after, level)
    base, t, r = evaluated(1)
    center = base[np.unique(t[r == 2])].mean(0)
    # Include every triangle incident on any skin vertex in the box,
    # including the neighbouring diagonals that can change at runtime.
    box = np.all(np.abs(base - center) < [62.0, 27.0, 46.0], axis=1)
    sub = np.any(box[t], axis=1) | ((r >= 1) & (r <= 3))
    # Blender emits two consecutive triangles for the original skin quads.
    ns = int(np.sum(r == 0))
    if ns % 2 or np.any(r[:ns]):
        raise ValueError("Check skin triangle layout")
    sub[:ns] = np.repeat(sub[:ns].reshape(-1, 2).any(1), 2)
    ids = np.unique(t[sub])
    fixed = np.searchsorted(ids, t[sub])
    region = r[sub]
    rest = base[ids].astype(float)
    eyes = pivots(rest, fixed, region)
    origins = centers(rig)
    rows = []
    with Contacts(rest, fixed) as tree:
        for act, y, p, u, ctrl in poses(cfg):
            rotations = setpose(rig, keys, ctrl)
            v, tri, mat = evaluated(1)
            if not np.array_equal(mat, r):
                raise ValueError("Materials changed")
            live = np.searchsorted(ids, tri[sub])
            if np.any(live >= len(ids)) or not np.array_equal(ids[live], tri[sub]):
                raise ValueError("Changing face set")
            xyz = v[ids].astype(float)
            error = residual(eyes, rest, xyz, rotations, origins)
            hits = by_type(region, classify(region, tree.pairs(xyz))[0])
            if np.array_equal(live, fixed):
                alt = hits
            else:
                with Contacts(xyz, live) as b:
                    alt = by_type(region, classify(region, b.pairs(xyz))[0])
            interior = alignment(bpy.context.scene)
            if len(interior) != (2 if after else 0):
                raise ValueError("Chamber mismatch")
            visible = apertures(xyz, live, region, center) if u in (0.0, 1.0) else None
            leak = u == 1.0 and max(w["area"] for w in visible) > 0.12
            rows.append(
                dict(
                    action=act,
                    yaw=y,
                    pitch=p,
                    blink=u,
                    static=hits,
                    evaluated=alt,
                    rigid_mm=error,
                    aperture=visible,
                    leak=bool(leak),
                    interior=interior,
                )
            )
    return rows


def analyze(rows):
    return dict(
        count=len(rows),
        hits=sum(bool(r["static"] or r["evaluated"]) for r in rows),
        leak=sum(r["leak"] for r in rows),
        peak=max(r["rigid_mm"] for r in rows),
        seal=max(w["area"] for r in rows if r["blink"] == 1.0 for w in r["aperture"]),
        chamber=max(max(r["interior"].values(), default=0.0) for r in rows),
    )


def run(tag, levels=(0, 2)):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    for actor in ACTORS:
        install_pair(out, actor)
    records = {}
    for actor in ACTORS:
        records[actor] = {}
        for level in levels:
            for flag in [False, True]:
                rows = assess(out, actor, flag, level)
                report = analyze(rows)
                key = ("optical" if flag else "stock") + str(level)
                records[actor][key] = dict(stats=report, rows=rows)
                print(actor, key, report, round(monotonic() - tick, 2), flush=True)
    write(out / "pair.json", dict(cast=records, seconds=round(monotonic() - tick, 2)))
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 2])
    run(**vars(cli.parse_args()))
