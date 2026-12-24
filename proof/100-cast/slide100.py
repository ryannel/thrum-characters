"""Find and install collision-free nonlinear paths between jaw extrema."""

from time import monotonic
import argparse
import numpy as np
from target import read, write, HOME, SUBJECT, digest
from cache100 import valid
from harness.occlusal_slide import bell, jaw, choose_arc
from harness.lip_support import Support
from conform import islands
from lip_rings import BOOTH
from occlusion100 import cached
from interior import components
from canthus100 import shape
from master import axes, write_coords
from inspect_master import open_file, bpy

SLIDE = "Corrective jaw glide"


def solve(d, oral, raw, steps):
    v = d["p"][0].astype(float)
    names = list(d["names"])
    low = d["low"]

    def move(k):
        return d["p"][names.index(k)].astype(float) - v

    opening = move("jawOpen")

    def add(x, a):
        p = x + a * opening
        p[low] = (
            jaw(
                v[low],
                a,
                oral["basis"][0],
                float(oral["angle"]),
                oral["pivot"] * 1.0e3,
                oral["glide"][0] * 1.0e3,
            )
            + x[low]
            - v[low]
        )
        return p

    def clear(p):
        return not components(p, d["t"], d["r"])[0]

    arcs = {}
    for k in ("jawForward", "jawLeft", "jawRight"):
        increment = move(k)
        a, bad = choose_arc(lambda t, u: clear(add(v + t * increment, u)), steps=steps)
        print(k, a, len(bad), flush=True)
        arcs[k] = dict(gain=a, failed=bad)
    common = max(arcs["jawLeft"]["gain"], arcs["jawRight"]["gain"])
    for k in ("jawLeft", "jawRight"):
        if all(
            clear(add(v + t * move(k), common * bell(t)))
            for t in np.arange(1, steps) / steps
        ):
            arcs[k]["gain"] = common
    # A sideways lip translation can sweep through a canine at its midpoint.
    # Solve one passive pressure field shared across the full path.
    deltas = {}
    q, _, tag = islands()
    mask = np.isin(
        np.arange(len(raw)),
        np.r_[np.unique(q[tag == 1]), np.unique(np.asarray(BOOTH)[:, :5])],
    )
    support = Support(q, d["lip"], mask)
    tri = d["t"][np.isin(d["r"], [4, 6])]
    skin = d["ix"] < len(raw)
    ids = d["ix"][skin]
    for k in ("mouthLeft", "mouthRight"):
        dy = move(k)
        delta = np.zeros_like(raw)
        for t in np.arange(1, steps) / steps:
            p = v + t * dy
            scale = bell(t)
            p[skin] += delta[ids] * scale
            if clear(p):
                continue
            base = raw.copy()
            base[ids] = p[skin]
            correction, _ = support.correct(base, tri, p, margin=0.36)
            delta += correction / scale
        for t in np.arange(1, steps) / steps:
            p = v + t * dy
            p[skin] += delta[ids] * bell(t)
            if not clear(p):
                raise ValueError(f"{k} pressure at {t}")
        if abs(delta).max() > 1.0e-5:
            deltas[k] = delta
        print(k, abs(delta).max(), flush=True)
    return arcs, deltas


def source(driver, symbol, keys, key):
    var = driver.variables.new()
    var.name = symbol
    var.type = "SINGLE_PROP"
    target = var.targets[0]
    target.id_type = "KEY"
    target.id = keys
    target.data_path = keys.key_blocks[key].path_from_id("value")


def channel(body, label, values):
    key = body.shape_key_add(name=label, from_mix=False)
    if key.name != label:
        raise ValueError("Duplicate correction")
    write_coords(key.data, values)
    driver = key.driver_add("value").driver
    driver.type = "SCRIPTED"
    return driver


def install(body, rig, arcs, deltas):
    keys = body.data.shape_keys
    base = shape(keys.key_blocks[0].data)
    for k, x in deltas.items():
        corr = channel(body, "Corrective lip travel " + k, base + axes(x * 0.001))
        source(corr, "t", keys, k)
        corr.expression = "4*t*(1-t)"
    driver = channel(body, SLIDE, shape(keys.key_blocks["jawOpen"].data))
    terms = []
    for i, (k, rec) in enumerate(arcs.items()):
        var = f"u{i}"
        source(driver, var, keys, k)
        terms.append(f"{4.*rec['gain']:.8f}*{var}*(1-{var})")
    source(driver, "o", keys, "jawOpen")
    driver.expression = "(1-o)*(1-o)*(" + "+".join(terms) + ")"
    links = 0
    for f in rig.animation_data.drivers:
        if not f.data_path.startswith('pose.bones["Jaw"].'):
            continue
        dr = f.driver
        path = keys.key_blocks["jawOpen"].path_from_id("value")
        if not any(
            z.name == "a0" and z.targets[0].data_path == path for z in dr.variables
        ):
            raise ValueError("Check rig")
        source(dr, "arc", keys, SLIDE)
        dr.expression = dr.expression.replace("a0", "(a0+arc)")
        links += 1
    tongue = bpy.data.objects["Tongue"].data.shape_keys
    for f in tongue.animation_data.drivers:
        if f.data_path != tongue.key_blocks["jawOpen"].path_from_id("value"):
            continue
        dr = f.driver
        var = dr.variables[0].name
        dr.type = "SCRIPTED"
        source(dr, "arc", keys, SLIDE)
        dr.expression = var + "+arc"
        links += 1
    if links != 5:
        raise ValueError("Missing connection")
    keys.update_tag()
    body.data.update()
    bpy.context.view_layer.update()


def run(label, source, steps):
    tick = monotonic()
    d = cached(source, 0)
    src = HOME / str(d["source"])
    out = HOME / valid(label)
    if out == src or (out / SUBJECT.blend).exists():
        raise ValueError("Choose a fresh master")
    recipe = read(src / "recipes.json")
    bundle = HOME / recipe["options"]["src"]
    args = read(bundle / "acting.json")
    with np.load(HOME / args["src"] / "oral.npz") as oral, np.load(
        bundle / "basis.npz"
    ) as raw:
        angle = float(oral["angle"])
        arcs, deltas = solve(d, oral, raw["v"], steps)
    body, rig = open_file(src)
    install(body, rig, arcs, deltas)
    out.mkdir(exist_ok=True, parents=True)
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    report = read(src / "master.json")
    report["glide"] = dict(
        parent=report["sha256"],
        source=src.name,
        steps=steps,
        arcs=arcs,
        lip={k: float(abs(x).max()) for k, x in deltas.items()},
        seconds=round(monotonic() - tick, 2),
    )
    report["sha256"] = digest(file)
    write(out / "master.json", report)
    write(out / "recipes.json", dict(recipe, master=label))
    body, rig = open_file(out)
    keys = body.data.shape_keys
    for k, rec in arcs.items():
        keys.key_blocks[k].value = 0.5
        bpy.context.view_layer.update()
        gain = rec["gain"]
        if abs(keys.key_blocks[SLIDE].value - gain) > 1.0e-6:
            raise ValueError("Lost driver")
        if (
            abs(
                bpy.data.objects["Tongue"].data.shape_keys.key_blocks["jawOpen"].value
                - gain
            )
            > 1.0e-6
        ):
            raise ValueError("Lost tongue")
        if abs(rig.pose.bones["Jaw"].rotation_euler[0] - gain * angle) > 1.0e-6:
            raise ValueError("Lost hinge")
        keys.key_blocks[k].value = 0
    print("verified", label, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--source", default="sockets2")
    cli.add_argument("--steps", type=int, default=24)
    run(**vars(cli.parse_args()))
