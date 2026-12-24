"""Fit and install sampled release between expression extremes after reopening."""

from time import monotonic
import argparse
import numpy as np
from target import HOME, SUBJECT, write, read, digest
from cache100 import valid
from harness.lip_arc import fit, release
from harness.contact import crossings
from inspect_master import open_file, bpy
from perform import setup, change
from canthus100 import shape
from master import axes, write_coords
from slide100 import source


def search(src, steps):
    keys, _, v, t, r = setup(src, 0)
    n = len(keys[0].data)
    unit = release(v[:n])
    weight = np.linalg.norm(unit, axis=1)
    keep = (r == 0) & (weight[np.minimum(t, n - 1)].max(1) > 0.0005)
    tri = t[keep]
    idx = np.unique(tri)
    tri = np.searchsorted(idx, tri)
    states = {None: v[idx]}
    for k, rec in read(src / "recipes.json")["actions"].items():
        controls = rec["controls"]
        if "Detail " + k.title() in controls:
            states[k] = change(keys, controls)[idx]

    def check(v):
        return len(crossings(v * 0.001, tri)) == 0

    gains, edges = fit(states, unit[idx], check, steps)
    print(gains, edges, flush=True)
    return unit, gains, {str(pair): need for pair, need in edges.items()}


def install(label, master, steps):
    tick = monotonic()
    out, src = HOME / valid(label), HOME / valid(master)
    file = out / SUBJECT.blend
    if out == src or file.exists():
        raise ValueError("Choose a fresh master")
    meta = read(src / "master.json")
    if meta["sha256"] != digest(src / SUBJECT.blend):
        raise ValueError("Source changed")
    unit, gains, edges = search(src, steps)
    body, _ = open_file(src)
    if any(gains.values()):
        data = body.data.shape_keys
        key = body.shape_key_add(name="Corrective lip travel", from_mix=False)
        if key.name != "Corrective lip travel":
            raise ValueError("Already installed")
        key.slider_max = max(1.0, sum(gains.values()))
        write_coords(key.data, shape(data.key_blocks[0].data) + axes(unit * 0.001))
        driver = key.driver_add("value").driver
        driver.type = "SCRIPTED"
        terms = []
        for i, (k, w) in enumerate(gains.items()):
            if w <= 0:
                continue
            var = f"x{i}"
            source(driver, var, data, "Detail " + k.title())
            terms.append(f"{4*w:.8g}*{var}*(1-{var})")
        driver.expression = "+".join(terms)
        if len(driver.expression) > 250:
            raise ValueError("Split driver")
        data.update_tag()
        body.data.update()
    out.mkdir(exist_ok=True, parents=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    meta["lip_release"] = dict(
        source=master,
        parent=meta["sha256"],
        steps=steps,
        gains=gains,
        edges=edges,
        seconds=round(monotonic() - tick, 2),
    )
    meta["sha256"] = digest(file)
    write(out / "master.json", meta)
    write(out / "recipes.json", dict(read(src / "recipes.json"), master=label))
    print(label, meta["lip_release"]["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--master", required=True)
    cli.add_argument("--label", required=True)
    cli.add_argument("--steps", type=int, default=16)
    install(**vars(cli.parse_args()))
