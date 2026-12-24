"""Store offline trial layers on an unused copy of the complete character."""

from time import monotonic
import numpy as np
from target import read, write, HOME, SUBJECT, digest
from cache100 import valid
from inspect_master import open_file, bpy
from master import axes
from canthus100 import shape
from slide100 import source, channel
from perform import setup, change
from interior import components


def prepare(master, label, kind):
    src = HOME / valid(master)
    out = HOME / valid(label)
    if out.exists():
        raise FileExistsError(label)
    cfg = read(src / "master.json")
    if cfg["sha256"] != digest(src / SUBJECT.blend) or kind in cfg:
        raise ValueError("Check source")
    return cfg, src, out


def install(master, label, kind, tick, rows, *, jaw=None):
    """rows is keyed by action. Each value carries the mm delta, evaluated
    endpoint after change, and a JSON-compatible provenance record.
    """
    cfg, src, out = prepare(master, label, kind)
    recipe = read(src / "recipes.json")
    if jaw:
        for k, value in jaw.items():
            if k not in rows or not 0 <= value <= 1:
                raise ValueError("Check jaw amount and goal pose")
            recipe["actions"][k]["controls"]["jawOpen"] = float(value)

    def apply(body):
        base = shape(body.data.shape_keys.key_blocks[0].data)
        for k, (d, expected, info) in rows.items():
            name = "Detail " + k.title()
            if recipe["actions"][k]["controls"].get(name) != 1.0 or any(
                row["controls"].get(name)
                for key, row in recipe["actions"].items()
                if key != k
            ):
                raise ValueError("Non-exclusive corrective")
            dr = channel(body, "Corrective " + kind + " " + k, base + axes(d * 0.001))
            source(dr, "a", body.data.shape_keys, name)
            dr.expression = "a"
        body.data.shape_keys.update_tag()
        body.data.update()
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()

    # A displacement modifier sees a different normal after a coarse edit.
    # Record that response, then compare the same full stack on reload.
    keys, _, _, _, _ = setup(src, 0)
    apply(bpy.data.objects["Master"])
    target = {}
    for k, (_, expected, info) in rows.items():
        p = change(keys, recipe["actions"][k]["controls"])
        info["modifier_change"] = float(np.abs(p - expected).max())
        target[k] = p.copy()
    body, _ = open_file(src)
    apply(body)
    out.mkdir()
    bpy.context.preferences.filepaths.save_version = 0
    file = out / SUBJECT.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    sha = digest(file)
    write(out / "master.json", dict(sha256=sha, status="pending validation"))
    keys, _, p0, t, r = setup(out, 0)
    for k, (_, expected, info) in rows.items():
        p = change(keys, recipe["actions"][k]["controls"])
        info["reload_error"] = float(np.abs(p - target[k]).max())
        raw = shape(keys["Corrective " + kind + " " + k].data) - shape(keys[0].data)
        info["key_error"] = float(np.abs(raw * 1000.0 - axes(rows[k][0])).max())
        info["contacts"] = components(p, t, r)[0]
        print(k, info["reload_error"], info["contacts"])
        if (
            info["key_error"] > 0.001
            or info["reload_error"] > 0.002
            or info["contacts"]
        ):
            raise ValueError("Cage check")
    stats = dict(
        parent=master,
        prior=cfg["sha256"],
        seconds=round(monotonic() - tick, 2),
        actions={k: v[2] for k, v in rows.items()},
    )
    write(out / "master.json", dict(cfg, **{kind: stats, "sha256": sha}))
    write(out / "recipes.json", dict(recipe, master=label))
    print(label, list(rows), stats["seconds"], flush=True)
