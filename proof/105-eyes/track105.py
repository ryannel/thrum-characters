"""Fit visible margins in the frontal image only. Keep the second view for prediction."""

import argparse
from time import monotonic
import numpy as np
from socket105 import (
    ACTORS,
    OUT,
    read,
    write,
    valid,
    checksum,
    opened,
    setpose,
    evaluated,
    bpy,
)
from aperture105 import windows, calibrated
from inspection.projection import draw
from harness.eyelid_fit import central, curve, fit


def solve(folder, out, actor, level, relative, poses):
    cfg, body, rig, keys = opened(folder, actor, True, level)
    if "rest" in cfg:
        raise ValueError("Fit once on a plain master")
    cfg, pin = calibrated(cfg, actor, poses)
    items = {}
    for k, data, reason in windows(cfg["records"]["front"]):
        if reason:
            raise ValueError("No frontal reference")
        items[k] = data
    rest = items["neutral"]
    columns = [central(z.ref.raw) for z in rest]

    def margins(values):
        return np.stack(
            [
                curve(a, cols, z.pl.step)
                for a, cols, z in zip(values, columns, rest, strict=True)
            ]
        )

    def measure(ctrl):
        setpose(rig, keys, ctrl)
        v, t, r = evaluated(1)
        keep = v[t, 1].max(1) > 1290.0
        ix, tri = np.unique(t[keep], return_inverse=True)
        a = []
        for z in images:
            f = draw(z.cam, z.pl, v[ix], tri.reshape(-1, 3), r[keep] + 1)
            a.append((f.part >= 2) & (f.part <= 4))
        return margins(a)

    report = {}
    packs = {}
    residual = 0.0
    for name in ("neutral", *cfg["recipes"]):
        images = items[name]
        state = {} if name == "neutral" else cfg["recipes"][name]["controls"]
        direct = margins([z.ref.raw for z in images])
        flip = margins([z.second.raw for z in images])
        if not all(z.meta["repeatable"] for z in images) and name != "neutral":
            report[name] = dict(status="unstable")
            packs[name] = state
        else:
            packs[name], report[name] = fit(
                state, direct + relative * residual, flip + relative * residual, measure
            )
        if name == "neutral":
            residual = measure(packs[name]) - 0.5 * (direct + flip)
        print(actor, name, report[name], flush=True)
    setpose(rig, keys, packs["neutral"])
    body["Opening fit"] = "Front view only. Action controls in the accompanying JSON."
    for name, ctrl in packs.items():
        body["Action " + name] = ctrl
    file = out / (actor + ".blend")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    doc = read(folder / (actor + ".json"))
    doc["file"] = checksum(file)
    doc["aperture"] = dict(
        controls=packs,
        fit=report,
        poses=poses,
        calibration=pin,
        parent=folder.name,
        ledger=checksum(folder / (actor + ".json")),
        relative=relative,
        level=level,
    )
    write(out / (actor + ".json"), doc)
    return report


def run(tag, source="socket11", level=1, relative=0.4, poses="original"):
    if not 0 <= relative <= 1:
        raise ValueError("Invalid motion weighting")
    start = monotonic()
    out, folder = OUT / valid(tag), OUT / valid(source)
    out.mkdir()
    report = {a: solve(folder, out, a, level, relative, poses) for a in ACTORS}
    write(out / "fit.json", dict(cast=report, seconds=round(monotonic() - start, 2)))
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="socket11")
    cli.add_argument("--poses", default="original")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--relative", type=float, default=0.4)
    run(**vars(cli.parse_args()))
