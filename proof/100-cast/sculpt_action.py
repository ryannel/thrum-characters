"""Add an editable pose-space sculpt to a solved set of controls."""

from target import HOME, SUBJECT, write, read, digest
from cache100 import valid
from response100 import load_recipe, POSES
from canthus100 import shape
from master import axes, write_coords
from inspect_master import open_file, bpy
from harness.acting_sculpt import broad, safe
import numpy as np
import argparse
import time


def key(name):
    return "Detail " + name.capitalize()


def run(
    label,
    source="acting2",
    radius=17.0,
    ridge=0.106,
    amount=0.89,
    project=False,
    depth=0.0,
    maps=0.24,
    angles=0.68,
    spread=0.0,
):
    options = locals().copy()
    tick = time.monotonic()
    out, prior = [HOME / valid(k) for k in (label, source)]
    recipes, args, raw, cam = load_recipe(source)
    master = HOME / recipes["master"]
    if out in (master, prior):
        raise ValueError("Use a new label")
    out.mkdir(exist_ok=True, parents=True)
    b, r = open_file(master)
    shifts = {}
    info = {}
    if depth:
        from take100 import observation, portrait_data
        from harness.expression_depth import solve
        from harness.acting_sculpt import evaluate

        observation(args["rest"], "portrait")
        f0 = portrait_data(args["rest"])
        eyes = np.load(HOME / args["src"] / "blink.npz")
    for name in POSES:
        if name in ("seal", "blink"):
            continue
        row = recipes["actions"][name]
        state = row["controls"]
        delta = np.array(args["actions"][name]["change"])
        move, _ = broad(raw, cam, state, delta, radius, ridge, amount)
        move, result = safe(raw, cam, state, delta, move, project=project)
        if depth:
            photo = args["actions"][name]
            receipts, _ = observation(photo["key"], "portrait")
            f1 = portrait_data(photo["key"])
            posed, _ = evaluate(raw, cam, state)
            extra, diag = solve(
                raw["v"],
                posed + move,
                raw["q"],
                cam,
                eyes,
                f0,
                f1,
                np.array(photo["warp"]),
                maps,
                angles,
                depth,
                radius=spread,
            )
            move, result = safe(raw, cam, state, delta, move + extra, project=project)
            result.update(depth=diag, receipt=receipts)
        shifts[name] = move
        info[name] = result
        print(name, result, flush=True)
        state[key(name)] = 1.0
    base = shape(b.data.shape_keys.key_blocks[0].data)
    for name, v in shifts.items():
        new = b.shape_key_add(name=key(name), from_mix=False)
        if new.name != key(name):
            raise ValueError("Duplicate pose correction")
        write_coords(new.data, base + axes(v * 0.001))
        new.value = 0.0
    b.data.shape_keys.update_tag()
    b.data.update()
    np.savez_compressed(out / "residual.npz", **shifts)
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    report = read(master / "master.json")
    report["sculpts"] = dict(
        parent=report["sha256"],
        options=options,
        residual=digest(out / "residual.npz"),
        measurements=info,
        seconds=round(time.monotonic() - tick, 3),
    )
    report["sha256"] = digest(file)
    write(out / "master.json", report)
    b, _ = open_file(out)
    for name, v in shifts.items():
        if (
            np.max(
                abs(
                    shape(b.data.shape_keys.key_blocks[key(name)].data)
                    - base
                    - axes(v * 0.001)
                )
            )
            > 2.0e-7
        ):
            raise ValueError("Pose key changed")
    recipes.update(master=label, parent=digest(prior / "recipes.json"))
    write(out / "recipes.json", recipes)
    print("Sculpt", label, report["sculpts"]["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--source", default="acting2")
    cli.add_argument("--radius", type=float, default=17.0)
    cli.add_argument("--ridge", type=float, default=0.106)
    cli.add_argument("--depth", type=float, default=0.0)
    cli.add_argument("--maps", type=float, default=0.24)
    cli.add_argument("--spread", type=float, default=0.0)
    cli.add_argument("--angles", type=float, default=0.68)
    cli.add_argument("--project", action="store_true")
    cli.add_argument("--amount", type=float, default=0.89)
    run(**vars(cli.parse_args()))
