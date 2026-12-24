"""Evaluate underarm and joint parameterization changes independently of expression and hands."""

from target import HOME, write, digest
from bind import load
from multires import limit
from harness.elastic import stabilize, regions, all_halves, jacobian, stretches
from harness.contact import crossings
from harness.patch import subset
from base import triangles, catmull
import numpy as np
import argparse, shutil, time


def measure(p, q, rest, free):
    t = all_halves(q)
    t = t[free[t].max(1) > 0.05]
    J, h = jacobian(rest, t)
    a, b, *_ = stretches(J @ p)
    return dict(
        shortest=np.percentile(a, [0, 0.1, 1, 5, 50]).round(4).tolist(),
        longest=np.percentile(b, [50, 99, 100]).round(4).tolist(),
        narrow=int((a < 0.32).sum()),
    )


def run(
    source,
    label,
    floor=0.62,
    restore=0.35,
    pin=0.14,
    bend=0.24,
    levels=1,
    tighten=0.0,
    adaptive=False,
):
    folder = HOME / source
    dest = HOME / label
    if folder == dest:
        raise ValueError("Keep the control")
    dest.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    report = dict(
        source=source, restore=restore, floor=floor, pin=pin, bend=bend, levels=levels
    )
    report.update(tighten=tighten, adaptive=adaptive)
    fit, x = load()
    st = fit.stance(x)
    rest = st.space.geometry(st.mix[0, 2:])[: len(fit.space.skin)]
    bones = dict(np.load(folder / "joints.npz"))
    raw = np.load(folder / "level0.npz")
    v, q = raw["v"], raw["q"]
    free = regions(v, rest, q, bones, adaptive=adaptive)
    base = v - raw["delta"]
    if floor > 0:
        v, report["cage"] = stabilize(v, rest, q, free, floor, pin, bend, levels=levels)
        print("cage", report["cage"], flush=True)
    for i in range(3):
        file = f"level{i}.npz"
        initial = np.load(folder / file)
        if i:
            op, q = catmull(len(v), q)
            rest = op @ rest
            free = op @ free
            base = op @ v
            if adaptive:
                free = np.maximum(
                    free, regions(initial["v"], rest, q, bones, adaptive=True)
                )
            v = base + initial["delta"] * (1.0 - (1.0 - restore) * free[:, None])
            if tighten:
                ix, sub = subset(q, free > 0.005, 5)
                tmp, e = stabilize(
                    v[ix], rest[ix], sub, free[ix], tighten, pin, bend, levels=0
                )
                v[ix] = tmp
                report["solve" + str(i)] = e
        if not np.array_equal(q, initial["q"]):
            raise ValueError("Topology mismatch")
        idx, sub = subset(q, free > 0.001, 3)
        info = dict(
            before=measure(initial["v"], q, rest, free),
            after=measure(v, q, rest, free),
            limit=measure(limit(v, q), q, limit(rest, q), free),
            pairs=len(crossings(v[idx], triangles(sub))),
            filtered=len(crossings(limit(v[idx], sub), triangles(sub))),
            hash=digest(folder / file),
            drift_mm=np.percentile(
                np.linalg.norm((v - initial["v"])[idx], axis=1) * 1e3, [50, 90, 100]
            )
            .round(3)
            .tolist(),
        )
        report[str(i)] = info
        print(
            i,
            info["after"],
            "limit",
            info["limit"]["shortest"],
            info["pairs"],
            info["filtered"],
            info["drift_mm"],
            flush=True,
        )
        np.savez(dest / file, v=v, q=q, delta=v - base, free=free)
    for name in ("face.npz", "joints.npz", "blink.npz", "oral.npz"):
        if (folder / name).exists():
            shutil.copyfile(folder / name, dest / name)
    report["seconds"] = time.monotonic() - t
    write(dest / "stretch.json", report)
    print("seconds", report["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="hinge2")
    cli.add_argument("--label", required=True)
    cli.add_argument("--floor", type=float, default=0.62)
    cli.add_argument("--pin", type=float, default=0.14)
    cli.add_argument("--bend", type=float, default=0.24)
    cli.add_argument("--restore", type=float, default=0.35)
    cli.add_argument("--levels", type=int, default=1)
    cli.add_argument("--tighten", type=float, default=0.0)
    cli.add_argument("--adaptive", action="store_true")
    run(**vars(cli.parse_args()))
