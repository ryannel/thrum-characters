"""Store the calibrated forward glide and local funnel change on a new master."""

import argparse
from time import monotonic
import numpy as np
from correspond import valid, BASE, checksum
from target import read, write, SUBJECT
from perform import setup, change
from inspect_master import open_file, bpy
from installed import prepare
from interior import components
from path_fit import install_glide, install_funnel, circuit, KEY, SLIDE, F, J
from harness.lip_roll import ease
from slide100 import bell


def run(label, fit):
    tick = monotonic()
    path = BASE / valid(fit)
    plan = read(path / "fit.json")
    master = plan["master"]
    cfg, src, out = prepare(master, label, "actuator_paths")
    if (
        cfg["sha256"] != plan["asset"]
        or checksum(src / "recipes.json") != plan["recipe"]
        or checksum(path / "field.npy") != plan["field"]
    ):
        raise ValueError("Check prior and corrections")
    rec = read(src / "recipes.json")
    field = np.load(path / "field.npy", allow_pickle=False)
    jaw = plan["jaw"]
    lip = plan["lip"]
    if "driver" not in lip:
        raise ValueError("The transient alone cannot repair a reversed endpoint")

    def attach(keys):
        if circuit(keys).driver.expression != jaw["original"]:
            raise ValueError("New jaw path")
        if install_glide(keys, jaw["original"], jaw["gain"]) != jaw["driver"]:
            raise ValueError("Check expression")
        install_funnel(keys, field, lip)

    keys, _, _, _, _ = setup(src, 0)
    actions = {"rest": {}, **{k: x["controls"] for k, x in rec["actions"].items()}}
    trials = {**actions, J: {J: 1.0}, F: {F: 1.0}}
    for k in (J, F):
        for x in [0.17, 0.455, 0.54, 0.81, 0.905, 0.985]:
            trials[f"{k}/{x:g}"] = {k: x}
    before = {}
    drive = {}
    for k, state in trials.items():
        before[k] = change(keys, state)
        drive[k] = float(keys[SLIDE].value)
    attach(keys)
    predicted = {k: change(keys, state) for k, state in trials.items()}
    body, _ = open_file(src)
    attach(body.data.shape_keys.key_blocks)
    out.mkdir()
    bpy.context.preferences.filepaths.save_version = 0
    file = out / SUBJECT.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    sha = checksum(file)
    write(out / "master.json", dict(sha256=sha, status="verification"))
    keys, _, _, t, r = setup(out, 0)
    results = {}
    for k, state in trials.items():
        q = change(keys, state)
        amount = float(keys[KEY].value)
        a = ease(lip["lo"], 1.0, state.get(F, 0.0))
        x = state.get(J, 0.0)
        j = drive[k] + jaw["gain"] * bell(x) * (1.0 - state.get("jawOpen", 0.0)) ** 2
        driver = max(abs(keys[SLIDE].value - j), abs(amount - a))
        diff = np.linalg.norm(q - before[k], axis=1)
        reload = float(np.max(abs(q - predicted[k])))
        movement = float(diff.max())
        hit = components(q, t, r)[0]
        if (
            hit
            or reload > 0.002
            or driver > 0.00002
            or ((k in actions or k == J) and movement > 0.002)
        ):
            raise ValueError((k, hit, reload, driver, movement))
        results[k] = dict(
            contacts=hit,
            reload_mm=reload,
            displacement_mm=movement,
            driver_error=float(driver),
            glide=float(keys[SLIDE].value),
            funnel=amount,
        )
        print(k, results[k], flush=True)
    seconds = round(monotonic() - tick, 2)
    write(
        out / "master.json",
        dict(
            cfg,
            sha256=sha,
            actuator_paths=dict(
                parent=master,
                prior=cfg["sha256"],
                fit=fit,
                receipt=checksum(path / "fit.json"),
                jaw=jaw["driver"],
                funnel=lip["driver"],
                trials=results,
                seconds=seconds,
            ),
        ),
    )
    write(out / "recipes.json", dict(rec, master=label))
    print(label, seconds, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("fit")
    run(**vars(cli.parse_args()))
