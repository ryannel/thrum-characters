"""Keep the evaluated sculpt, transport secondary form into the armature cage."""

import argparse
import shutil
import time
import numpy as np
from target import HOME, write, digest
from bind import load
from multires import limit
from base import triangles, catmull
from harness.contact import crossings
from harness.rebase import match, safe_step, local_fit


def run(source, label, bend, floor, pin):
    start = time.monotonic()
    out, src = HOME / label, HOME / source
    if out == src or out.parent != HOME or src.parent != HOME:
        raise ValueError("Use fresh working directories")
    out.mkdir(exist_ok=True, parents=True)
    fit, _ = load()
    keep = [
        k.startswith(("Head", "Neck")) or any(t in k for t in ("Hand", "Foot", "Toe"))
        for k in fit.space.bones[:-2]
    ]
    free = fit.space.skin[:, keep].sum(1) < 0.001
    with np.load(src / "level0.npz") as f:
        base = dict(f)
    with np.load(src / "level1.npz") as f:
        child = dict(f)
    with np.load(src / "level2.npz") as f:
        target = limit(f["v"], f["q"])
    v, q = base["v"], base["q"]
    delta, A, deviation = match(v, q, target, free, pin=pin, bend=bend)
    delta, weights = local_fit(v, q, delta, floor)
    step, lower = safe_step(v, q, delta, floor)
    shift = step * delta
    updated = v + shift
    if len(crossings(updated, triangles(q))):
        raise ValueError("Cage intersection")
    op, sub = catmull(len(v), q)
    if not np.array_equal(sub, child["q"]) or not np.allclose(
        op @ v + child["delta"], child["v"], atol=1e-8, rtol=0
    ):
        raise ValueError("Broken differential chain")
    base.update(v=updated, delta=base["delta"] + shift)
    child["delta"] = child["v"] - op @ updated
    changed = (A @ free.astype(float)) > 0.99

    def mm(d):
        return (
            np.percentile(1000 * np.linalg.norm(d, axis=1), [50, 90, 99, 100])
            .round(5)
            .tolist()
        )

    report = dict(
        source=source,
        bend=bend,
        pin=pin,
        floor=floor,
        parent=digest(src / "level0.npz"),
        control_points=int(free.sum()),
        step=step,
        backed_off=int((weights < 0.99).sum()),
        min_area=lower,
        update_mm=mm(shift[free]),
        before_mm=mm(deviation[changed]),
        after_mm=mm((target - A @ updated)[changed]),
    )
    np.savez(out / "level0.npz", **base)
    np.savez(out / "level1.npz", **child)
    for name in (
        "face.npz",
        "blink.npz",
        "joints.npz",
        "oral.npz",
        "level2.npz",
        "level3.npz",
        "level4.npz",
    ):
        if (src / name).exists():
            shutil.copyfile(src / name, out / name)
    report["seconds"] = round(time.monotonic() - start, 3)
    write(out / "rebase.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="guardedeyes")
    cli.add_argument("--label", required=True)
    cli.add_argument("--bend", type=float, default=0.011)
    cli.add_argument("--floor", type=float, default=0.44)
    cli.add_argument("--pin", type=float, default=0.004)
    run(**vars(cli.parse_args()))
