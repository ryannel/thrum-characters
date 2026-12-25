"""Store the optical closure and its release as two editable shape keys."""

from time import monotonic
import argparse
import numpy as np
from oral_stack import identity
from installed import prepare
from target import read, write, HOME, SUBJECT
from cache100 import valid
from correspond import BASE, checksum
from harness.lip_roll import Release
from inspect_master import open_file, bpy
from perform import setup, change
from interior import components
from slide100 import source, channel
from canthus100 import shape
from master import axes

KEYS = ("Corrective wet lip roll", "Corrective wet lip path")


def install(body, release, fields, exact):
    keys = body.data.shape_keys
    base = shape(keys.key_blocks[0].data)
    expr, mapping = release.driver()
    first = channel(body, KEYS[0], base + axes(fields[0] * 0.001))
    for symbol, key in mapping.items():
        source(first, symbol, keys, key)
    first.expression = expr
    mid = channel(body, KEYS[1], base + axes(fields[1] * 0.001))
    source(mid, "w", keys, KEYS[0])
    mid.expression = "4*w*(1-w)"
    if exact:
        # New Blender driver F-curves include two identity keys. Their
        # keyframe tolerance snaps 0.999911 to 1. Leave a direct connection.
        for key in KEYS:
            curve = keys.animation_data.drivers.find(
                keys.key_blocks[key].path_from_id("value")
            )
            if curve.driver.expression not in {expr, "4*w*(1-w)"}:
                raise ValueError("Check driver identity")
            curve.keyframe_points.clear()
    keys.update_tag()
    body.data.update()
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    for d in (first, mid):
        if not d.is_valid or not d.is_simple_expression:
            raise ValueError("Check driver " + d.expression)
    return expr


def run(label, fit, legacy_curve=False):
    tick = monotonic()
    path = BASE / valid(fit)
    info = read(path / "fit.json")
    master = info["source"]["tag"]
    if (
        info["source"] != identity(master)
        or checksum(path / "roll.npz") != info["fields"]
    ):
        raise ValueError("Unverified rig or fitted fields")
    if info["phases"][-1]["failed"] or info["phases"][-1]["selected"] is not None:
        raise ValueError("Check motion")
    release = Release(**info["release"])
    with np.load(path / "roll.npz") as f:
        fields = (f["closed"], f["mid"])
    cfg, src, out = prepare(master, label, "wet_roll")
    recipe = read(src / "recipes.json")
    trials = {"rest": {}, **{k: r["controls"] for k, r in recipe["actions"].items()}}
    for k in ("jawLeft", "jawForward", "jawRight"):
        trials[k] = {k: 0.1}
    trials["release"] = {k: 0.2 * v for k, v in trials["oo"].items()}
    if not legacy_curve:
        trials["near_peak"] = {"jawForward": 0.17}
    keys, _, _, _, _ = setup(src, 0)
    prior = {k: change(keys, row) for k, row in trials.items()}
    expr = install(bpy.data.objects["Master"], release, fields, not legacy_curve)
    expected = {}
    scores = {}

    def evaluate(keys, k, row):
        v = change(keys, row)
        a = np.array([keys[key].value for key in KEYS])
        if not np.allclose(a, release.weights(row), rtol=0.0, atol=0.00002):
            raise ValueError(
                f"Different driver response {k} {a} {release.weights(row)}"
            )
        return v, a

    for k, row in trials.items():
        v, a = evaluate(keys, k, row)
        expected[k] = v
        diff = v - prior[k]
        goal = a[0] * fields[0] + a[1] * fields[1]
        peak = float(np.abs(diff).max())
        rigid = float(np.abs(diff[len(goal) :]).max())
        scores[k] = dict(
            drive=a.tolist(),
            peak=peak,
            rigid=rigid,
            modifier_mm=float(np.abs(goal - diff[: len(goal)]).max()),
        )
        if rigid > 0.002 or (a[0] == 0.0 and peak > 0.002):
            raise ValueError("A protected surface changed")
    body, _ = open_file(src)
    install(body, release, fields, not legacy_curve)
    out.mkdir()
    bpy.context.preferences.filepaths.save_version = 0
    file = out / SUBJECT.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    sha = checksum(file)
    write(out / "master.json", dict(sha256=sha, status="verification"))
    keys, _, _, t, r = setup(out, 0)
    for k, row in trials.items():
        v, a = evaluate(keys, k, row)
        rec = scores[k]
        rec["reload"] = float(np.abs(v - expected[k]).max())
        rec["contacts"] = components(v, t, r)[0]
        print(k, rec, flush=True)
        if rec["contacts"] or rec["reload"] > 0.002:
            raise ValueError("Verification failed")
    for key, d in zip(KEYS, fields, strict=True):
        u = (shape(keys[key].data) - shape(keys[0].data)) * 1000.0
        if np.max(np.abs(u - axes(d))) > 0.001:
            raise ValueError("Stored geometry changed")
    stats = dict(
        parent=master,
        prior=cfg["sha256"],
        fit=fit,
        receipt=checksum(path / "fit.json"),
        keys=list(KEYS),
        driver=expr,
        direct=not legacy_curve,
        actions=scores,
        seconds=round(monotonic() - tick, 2),
    )
    write(out / "master.json", dict(cfg, wet_roll=stats, sha256=sha))
    write(out / "recipes.json", dict(recipe, master=label))
    print(label, stats["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--fit", required=True)
    cli.add_argument("--legacy-curve", action="store_true")
    run(**vars(cli.parse_args()))
