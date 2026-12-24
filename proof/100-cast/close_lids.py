"""Expression-conditioned blink closure on a copy of the editable master."""

import argparse
import time
import numpy as np
from target import HOME, SUBJECT, write, read, digest
from cache100 import valid
from response100 import load_recipe
from canthus100 import shape
from master import AXES, axes, write_coords
from inspect_master import open_file, bpy
from harness.socket import lining
from harness.blink_mixture import adjustment
from sculpt_action import key

ACTIONS = ("smile", "sad", "aa", "oo")


def bind(data, channel, weights, side, state):
    blink = "eyeBlink" + side
    driver = channel.driver_add("value").driver
    driver.type = "SCRIPTED"

    def variable(symbol, source):
        item = driver.variables.new()
        item.name = symbol
        item.type = "SINGLE_PROP"
        t = item.targets[0]
        t.id_type = "KEY"
        t.id = data
        t.data_path = data.key_blocks[source].path_from_id("value")

    variable("b", blink)
    terms = []
    for i, k in enumerate(ACTIONS):
        amount = weights[k].get(blink, 0.0)
        name = f"p{i}"
        if amount or k == state:
            variable(name, key(k))
        if amount:
            terms.append(f"{amount:.8g}*{name}")
    baseline = "(" + ("+".join(terms) or "0") + ")"
    name = f"p{ACTIONS.index(state)}"
    driver.expression = f"{name}*min(1,max(0,(b-{baseline})/max(.01,1-{baseline})))"


def install(label, master="fold9", follow=0.72):
    start = time.monotonic()
    out, base = HOME / valid(label), HOME / valid(master)
    if out == base:
        raise ValueError("Use a new label")
    out.mkdir(exist_ok=True, parents=True)
    rec, args, raw, _ = load_recipe(master)
    shell = np.load(HOME / args["src"] / "blink.npz")
    controls = {k: rec["actions"][k]["controls"] for k in ACTIONS}
    body, _ = open_file(base)
    data = body.data.shape_keys
    keys = data.key_blocks
    v = shape(keys[0].data) @ AXES
    offset = v - raw["v"] * 0.001
    if np.max(abs(offset - offset.mean(0))) > 5e-7:
        raise ValueError("Changed rest shape")
    info = {}
    for side in ("Left", "Right"):
        rows = shell[side + "rings"]
        inside = lining(raw["q"], rows[0])
        center, radius = shell[side]
        center = center + offset.mean(0)
        blink = "eyeBlink" + side
        closed = shape(keys[blink].data) @ AXES - v
        for state, weights in controls.items():
            motion = sum(
                a * (shape(keys[n].data) @ AXES - v)
                for n, a in weights.items()
                if not n.startswith("eyeBlink")
            )
            delta, rot = adjustment(
                v, closed, motion, rows, inside, center, radius, follow
            )
            name = "Corrective Lid " + side + " " + state.title()
            channel = body.shape_key_add(name=name, from_mix=False)
            if name != channel.name:
                raise ValueError("Duplicate closure")
            write_coords(channel.data, axes(v + delta))
            channel.value = 0.0
            bind(data, channel, controls, side, state)
            info[name] = dict(
                max_mm=round(float(np.linalg.norm(delta, axis=1).max() * 1000), 4),
                roll=np.rad2deg(rot).round(3).tolist(),
            )
    data.update_tag()
    body.data.update()
    dest = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)
    report = read(base / "master.json")
    report["closure"] = dict(
        parent=report["sha256"],
        source=master,
        follow=follow,
        channels=info,
        seconds=round(time.monotonic() - start, 3),
    )
    report["sha256"] = digest(dest)
    write(out / "master.json", report)
    write(out / "recipes.json", dict(rec, master=label))
    print(report["closure"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--master", default="fold9")
    cli.add_argument("--follow", type=float, default=0.72)
    install(**vars(cli.parse_args()))
