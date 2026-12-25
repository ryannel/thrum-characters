"""Write reversible dental, jaw-following tongue and oral skin layers to Blender."""

import argparse
from time import monotonic
import numpy as np
from bind107 import Stage
from cache100 import valid, read, write, digest
from data107 import OUT
from installed import prepare
from target import HOME, SUBJECT
from inspect_master import open_file, bpy
from canthus100 import shape
from master import axes, write_coords
from slide100 import source, channel
from perform import setup, change
from interior import components


def controls(obj, offsets, names, keys):
    base = shape(obj.data.shape_keys.key_blocks[0].data)
    if (
        base.shape != offsets.shape[1:]
        or len(names) != len(offsets)
        or names[0]
        or not np.isfinite(offsets).all()
    ):
        raise ValueError("Check editable rows")
    layers = []
    for i, (values, n) in enumerate(zip(offsets, names, strict=True)):
        if not i:
            lyr = obj.shape_key_add(name="Corrective arch foundation", from_mix=False)
            write_coords(lyr.data, base + axes(values * 0.001))
            lyr.value = 1.0
        else:
            title = "Corrective arch " + (
                " + ".join(n) if len(n) < 2 or n[0] != n[1] else n[0] + " path"
            )
            d = channel(obj, title, base + axes(values * 0.001))
            source(d, "u", keys, n[0])
            if len(n) == 1:
                d.expression = "u"
            elif n[0] != n[1]:
                source(d, "v", keys, n[1])
                d.expression = "4*u*v"
            elif n[0] == "jawOpen":
                source(d, "g", keys, "Corrective jaw glide")
                d.expression = "4*(u+g)*(1-u-g)"
            else:
                d.expression = "4*u*(1-u)"
            lyr = obj.data.shape_keys.key_blocks[title]
            # Default driver F-curves snap inputs just inside the last
            # key to 1.0. Use the actual expression result unmodified.
            curve = next(
                f
                for f in obj.data.shape_keys.animation_data.drivers
                if f.data_path == lyr.path_from_id("value")
            )
            if curve.driver != d:
                raise ValueError("Check driver binding")
            curve.keyframe_points.clear()
            curve.update()
            lyr.slider_min = -2.0
            lyr.slider_max = 4.0
        layers.append(lyr.name)
    obj.data.shape_keys.update_tag()
    obj.data.update()
    return layers


def build(body, stage):
    data = stage.model
    names = stage.doc["report"]["channels"]
    tongue = bpy.data.objects["Tongue"]
    teeth = bpy.data.objects["Teeth"]
    skin = stage.m["skin"]
    if not np.array_equal(data["indices"], stage.m["ix"][skin]):
        raise ValueError("Missing soft controls")
    D = data["shape"]
    keys = body.data.shape_keys
    base = np.zeros((len(names), len(body.data.vertices), 3))
    base[:, data["indices"]] = D[:, skin]
    layers = controls(body, base, names, keys)
    if controls(tongue, D[:, stage.m["tongue"]], names, keys) != layers:
        raise ValueError("Check tongue channels")
    orig = shape(teeth.data.shape_keys.key_blocks[0].data)
    delta = data["dental"]
    if delta.shape != orig.shape or not np.isfinite(delta).all():
        raise ValueError("Check dental shape")
    layer = teeth.shape_key_add(name="Anatomical arch trial", from_mix=False)
    write_coords(layer.data, orig + axes(delta * 0.001))
    layer.value = 1.0
    teeth.data.shape_keys.update_tag()
    teeth.data.update()
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    return layers


def verify(out, stage, names, trial, prior):
    keys, _, _, t, r = setup(out, 0)
    m = stage.m
    # Compare against the same material addresses on the frontal half of
    # the face. The eye assembly can have different optics on the host.
    live = np.r_[m["skin"], m["tongue"], m["teeth"]]
    index = m["ix"][live]
    h = m["rest"][m["teeth"][~m["moving"]]]
    y = change(keys, {})[m["ix"][m["teeth"][~m["moving"]]]]
    shift = (h + stage.model["dental"][~m["moving"]] - y).mean(0)
    if abs(shift[[0, 2]]).max() > 0.001 or np.linalg.norm(shift) > 30:
        raise ValueError("Check alignment")
    jaw = bpy.data.objects["Tongue"].data.shape_keys.key_blocks
    log = {}
    for i in trial:
        k = stage.names[i]
        state = stage.rec["states"][k]["controls"]
        values = change(keys, state)
        expected = stage.position(i)
        # The host can include optical changes compared to the mouth
        # measurement copy. Test the realised change on that host.
        original = m["rest"] + m["d"][i]
        diff = (values[index] - prior[i]) - (expected - original)[live]
        err = np.linalg.norm(diff, axis=1)
        driven = np.asarray([[q[x].value for x in names] for q in (keys, jaw)])
        ctrl = float(np.max(abs(driven - stage.F[i])))
        bad = components(values, t, r)[0]
        log[k] = dict(
            peak=float(max(err)),
            count_gt_002=int((err > 0.02).sum()),
            drive_error=ctrl,
            contacts=bad,
            dental=float(np.max(err[m["teeth"]])),
            tongue=float(np.max(err[m["tongue"]])),
            skin_p99=float(np.quantile(err[m["skin"]], 0.99)),
        )
        if k.startswith("target") or bad:
            print(k, round(max(err), 4), round(ctrl, 5), bad, flush=True)
    return log


def run(label, study, master="corneas2", full=False, gate=False):
    tick = monotonic()
    cfg, src, out = prepare(master, label, "paired_arch")
    doc = read(OUT / valid(study) / "bind.json")
    stage = Stage(study, doc["travel"])
    rec = read(src / "recipes.json")
    if rec["actions"] != read(HOME / stage.rec["host"] / "recipes.json")["actions"]:
        raise ValueError("Host uses a different performance")
    if (
        master != stage.rec["host"]
        and cfg.get("corneal_surface", {}).get("prior") != stage.rec["master"]
    ):
        raise ValueError("Verify parent on optical trial")
    trial = [
        i
        for i, n in enumerate(stage.names)
        if full
        or i < 22
        or n.startswith(
            (
                "control/jaw",
                "partial/jaw",
                "control/tongue",
                "between/smile",
                "between/aa",
            )
        )
    ]
    kb, _, _, _, _ = setup(src, 0)
    prior = {
        i: change(kb, stage.rec["states"][stage.names[i]]["controls"])[
            stage.m["ix"]
        ].copy()
        for i in trial
    }
    body, _ = open_file(src)
    layers = build(body, stage)
    out.mkdir()
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    data = dict(
        parent=master,
        prior=cfg["sha256"],
        study=study,
        formula=digest(OUT / study / "bind.json"),
        layers=layers,
    )
    current = dict(cfg, sha256=digest(file), paired_arch=data)
    write(out / "master.json", current)
    write(out / "recipes.json", dict(rec, master=label))
    log = verify(out, stage, layers, trial, prior)
    data.update(verification=log, seconds=round(monotonic() - tick, 2))
    write(out / "arch_verification.json", data)
    bad = [
        n
        for n, r in log.items()
        if r["contacts"]
        or r["drive_error"] > 1.0e-5
        or max(r["dental"], r["tongue"]) > 0.003
    ]
    print(
        label,
        len(log),
        len(bad),
        max(r["peak"] for r in log.values()),
        data["seconds"],
        flush=True,
    )
    if gate and bad:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("study")
    cli.add_argument("--master", default="corneas2")
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
