"""Separate intrinsic detail from vulnerable differential movement at joints."""

import time
import shutil
import argparse
import numpy as np
from target import HOME, write, digest
from bind import load
from sculpt_layers import protect, stats
from base import triangles, catmull
from harness.patch import subset
from harness.contact import crossings
from harness.elastic import all_halves, jacobian, stretches
from harness.relieffit import bounded_relief, curvature_gain


def run(source, label, keep=1, slope=None, curvature=None):
    if not 0 <= keep <= 1:
        raise ValueError("Check detail gain")
    t0 = time.monotonic()
    src, dest = HOME / source, HOME / label
    if src == dest or src.parent != HOME or dest.parent != HOME:
        raise ValueError("Choose distinct locations")
    dest.mkdir(exist_ok=True, parents=True)
    info = dict(source=source, gain=keep, limit=slope, curvature=curvature)
    fit, _ = load()
    rig = dict(np.load(src / "joints.npz"))
    layers = []
    for name in ("face.npz", "blink.npz", "joints.npz", "oral.npz", "level0.npz"):
        shutil.copyfile(src / name, dest / name)
    for i in range(5):
        path = src / f"level{i}.npz"
        if not path.exists():
            break
        with np.load(path) as fp:
            layer = dict(fp)
        layers.append(layer)
        if i == 0:
            work, q = layer["v"], layer["q"]
            continue
        op, q = catmull(len(work), q)
        if not np.array_equal(q, layer["q"]):
            raise ValueError("Unexpected topology")
        base = op @ work
        if not np.allclose(
            op @ layers[-2]["v"] + layer["delta"], layer["v"], atol=1e-8, rtol=0
        ):
            raise ValueError("Invalid input layers")
        delta = layer["delta"].copy()
        report = dict(parent=digest(path))
        if i <= 2:
            free = protect(layers, fit.space, rig)
            idx, sub = subset(q, free > 0.0001, 4)
            x = base[idx]
            goal = delta[idx] * free[idx, None] * keep
            if curvature is not None:
                gain = curvature_gain(x, sub, goal, curvature)
                goal *= gain[:, None]
                report["bent"] = int((gain < 0.95).sum())
            if slope is not None:
                goal, report["filter"] = bounded_relief(x, sub, goal, slope)
            delta[idx] += goal - delta[idx] * free[idx, None]
            posed = x + delta[idx]
            J, _ = jacobian(x, all_halves(sub))
            lo, hi, *_ = stretches(J @ posed)
            contacts = len(crossings(posed, triangles(sub)))
            if contacts:
                raise ValueError(f"{contacts} contacts at L{i}")
            report.update(
                range=[float(lo.min()), float(hi.max())],
                change_mm=stats(np.linalg.norm(posed - layer["v"][idx], axis=1) * 1e3),
            )
        work = base + delta
        layer_out = dict(layer, v=work, delta=delta)
        info[str(i)] = report
        print(i, report.get("range"), report.get("change_mm"), flush=True)
        np.savez(dest / path.name, **layer_out)
    info["seconds"] = time.monotonic() - t0
    write(dest / "balance.json", info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="guardedeyes")
    cli.add_argument("--label", required=True)
    cli.add_argument("--keep", type=float, default=1.0)
    cli.add_argument("--slope", type=float)
    cli.add_argument("--curvature", type=float)
    run(**vars(cli.parse_args()))
