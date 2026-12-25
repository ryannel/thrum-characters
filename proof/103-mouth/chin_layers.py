"""Trace material movement to the existing Blender shape channels, in memory."""

import argparse
from time import monotonic
import numpy as np
from chin_master import rig
from inspection.chin_motion import Mandible
from mouth103 import OUT, valid, write, identity
from perform import change


def points(rest, span, seam, fixed):
    local = (rest - seam) * (63.0 / span)
    x, y, z = local.T
    keep = (abs(x) < 14) & (y < -22) & (y > -54) & (z > -30) & ~fixed
    dirs = np.radians(np.arange(5.0, 90.0, 10.0))
    axes = np.c_[np.zeros(len(dirs)), -np.sin(dirs), np.cos(dirs)]
    if not keep.any():
        raise ValueError("Missing chin")
    ids = np.unique(np.flatnonzero(keep)[np.argmax(local[keep] @ axes.T, axis=0)])
    if len(ids) < 3 or np.ptp(y[ids]) < 6:
        raise ValueError("Incomplete chin support")
    return ids


def components(q):
    return dict(
        mean=q.mean(0).tolist(),
        peak=float(np.linalg.norm(q, axis=1).max()),
        values=q.tolist(),
    )


def run(tag, master="slip3", actions=("aa", "smile", "ee", "labial", "bite")):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    src = identity(master)
    f, p, upper, lower, span, mask, skin = rig(master)
    ids = points(p[: len(mask)], span, f.seam, mask)

    def sample(state):
        xyz = change(f.keys, state) + f.origin
        vals = {
            key.name: float(key.value)
            for key in f.keys[1:]
            if not key.mute and abs(key.value) > 1e-6
        }
        return xyz, vals

    reports = {}
    for k in actions:
        state = f.rec["actions"][k]["controls"]
        r, a = sample({})
        q, b = sample(state)
        jaw = Mandible.from_rows(r, q, upper, lower)
        before = r[ids]
        live = q[ids] - before
        trace = {}
        total = np.zeros_like(live)
        for name in sorted(set(a) | set(b)):
            w = [a.get(name, 0.0), b.get(name, 0.0)]
            key = f.keys[name]
            key.mute = True
            try:
                # A shared corrective can affect both endpoints.
                rest = sample({})[0][ids] if w[0] else before
                moved = sample(state)[0][ids] if w[1] else q[ids]
                value = live - (moved - rest)
            finally:
                key.mute = False
            total += value
            trace[name] = dict(weights=w, **components(value))
        if np.max(abs(sample(state)[0] - q)) > 0.001:
            raise ValueError("Mute did not restore")
        residual = components(live - total)
        rigid = jaw.transport(before) - before
        reports[k] = dict(
            live=components(live),
            jaw=components(rigid),
            skin=components(live - rigid),
            residual=residual,
            trace=trace,
        )
        order = sorted(trace, key=lambda name: -trace[name]["peak"])
        print(
            k,
            "live",
            live.mean(0).round(2),
            "jaw",
            rigid.mean(0).round(2),
            "nonlinear",
            round(residual["peak"], 3),
            flush=True,
        )
        for n in order[:4]:
            print("   ", n, np.round(trace[n]["mean"], 2))
    if identity(master) != src:
        raise ValueError("Source changed")
    result = dict(
        source=src,
        indices=ids.tolist(),
        rest=p[ids].tolist(),
        span=span,
        actions=reports,
        seconds=round(monotonic() - tick, 2),
    )
    write(out / "layers.json", result)
    print(tag, result["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="slip3")
    cli.add_argument(
        "--actions", nargs="+", default=["aa", "smile", "ee", "labial", "bite"]
    )
    run(**vars(cli.parse_args()))
