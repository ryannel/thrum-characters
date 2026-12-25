"""Store separate exposure and path correctives on an unused Blender master."""

import argparse
from time import monotonic
import numpy as np
from mouth103 import read, write, OUT, SUBJECT, checksum, identity, valid
from installed import prepare
from canthus100 import shape
from master import axes
from slide100 import source, channel
from inspect_master import open_file, bpy
from perform import setup, change
from interior import components
from articulation100 import blend


def run(label, fit):
    tick = monotonic()
    path = OUT / valid(fit)
    plan = read(path / "fit.json")
    master = plan["parent"]["tag"]
    kind = "exposure"
    cfg, src, out = prepare(master, label, kind)
    if plan["parent"] != identity(master) or any(
        checksum(path / k) != v for k, v in plan["files"].items()
    ):
        raise ValueError("Check prior and corrections")
    rec = read(src / "recipes.json")
    actions = plan["actions"]
    basis = ["Detail " + k.title() for k in actions]
    endpoint = np.load(path / "field.npy", allow_pickle=False)
    middle = np.load(path / "mid.npy", allow_pickle=False)
    keys, _, _, _, _ = setup(src, 0)
    n = len(keys[0].data)
    if any(
        v.shape != (len(basis), n, 3) or not np.isfinite(v).all()
        for v in (endpoint, middle)
    ):
        raise ValueError("Check topology")
    prefixes = {"exposure": (endpoint, "t"), "slip": (middle, "4*t*(1-t)")}

    def attach(body):
        kb = body.data.shape_keys
        base = shape(kb.key_blocks[0].data)
        for tag, (field, expression) in prefixes.items():
            for i, k in enumerate(actions):
                driver = channel(
                    body, "Corrective " + tag + " " + k, base + axes(field[i] * 0.001)
                )
                source(driver, "t", kb, basis[i])
                driver.expression = expression
        kb.update_tag()
        body.data.update()
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()

    poses = {"rest": {}, **{k: x["controls"] for k, x in rec["actions"].items()}}
    for k, c in poses.items():
        if [c.get(key, 0.0) for key in basis] != [float(k == a) for a in actions]:
            raise ValueError("Shared reference channel")
    trials = poses.copy()
    for a, b in [("rest", "smile"), ("rest", "aa"), ("smile", "aa"), ("sad", "smile")]:
        for u in [0.25, 0.5, 0.75]:
            trials[f"{a}-{b}/{u:g}"] = blend(poses[a], poses[b], u)
    before = {k: change(keys, state) for k, state in trials.items()}
    attach(bpy.data.objects["Master"])
    target = {k: change(keys, state) for k, state in trials.items()}
    body, _ = open_file(src)
    attach(body)
    out.mkdir()
    bpy.context.preferences.filepaths.save_version = 0
    file = out / SUBJECT.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    sha = checksum(file)
    write(out / "master.json", dict(sha256=sha, status="verification"))
    keys, _, _, t, r = setup(out, 0)
    # The displacement modifier rotates with the lip normal. Check the stored
    # shape directly, report its nonlinear evaluated response separately and
    # compare the full modifier stack before and after the file round trip.
    errors = {}
    for tag, (field, expression) in prefixes.items():
        for i, k in enumerate(actions):
            key = "Corrective " + tag + " " + k
            raw = shape(keys[key].data) - shape(keys[0].data)
            errors[key] = float(np.abs(1000 * raw - axes(field[i])).max())
    if max(errors.values()) > 0.001:
        raise ValueError("Check stored delta")
    results = {}
    for k, state in trials.items():
        q = change(keys, state)
        w = np.array([state.get(key, 0.0) for key in basis])
        delta = q - before[k]
        goal = np.einsum("i,ijk->jk", w, endpoint) + np.einsum(
            "i,ijk->jk", 4 * w * (1 - w), middle
        )
        observed = np.array(
            [
                [keys["Corrective " + tag + " " + action].value for action in actions]
                for tag in prefixes
            ]
        )
        drive = float(np.max(abs(observed - np.array([w, 4 * w * (1 - w)]))))
        first = float(np.abs(delta[:n] - goal).max())
        fixed = float(np.abs(delta[n:]).max())
        reload = float(np.max(abs(q - target[k])))
        hit = components(q, t, r)[0]
        results[k] = dict(
            contacts=hit,
            drive=drive,
            modifier_mm=first,
            rigid_mm=fixed,
            reload_mm=reload,
            peak_mm=float(np.linalg.norm(delta, axis=1).max()),
        )
        print(k, results[k], flush=True)
        if (
            hit
            or reload > 0.002
            or fixed > 0.002
            or drive > 0.00002
            or (not w.any() and first > 0.002)
        ):
            raise ValueError("Check reload and control mapping")
    elapsed = round(monotonic() - tick, 2)
    stats = dict(
        parent=master,
        prior=cfg["sha256"],
        fit=fit,
        receipt=checksum(path / "fit.json"),
        stored_error_mm=errors,
        layers=list(prefixes),
        trials=results,
        seconds=elapsed,
    )
    write(out / "master.json", dict(cfg, sha256=sha, exposure=stats))
    write(out / "recipes.json", dict(rec, master=label))
    print(label, elapsed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("fit")
    run(**vars(cli.parse_args()))
