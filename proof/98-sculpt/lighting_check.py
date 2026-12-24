"""Evaluate fine-form transfer within the fitting cameras before freezing the surface."""

import numpy as np
import argparse
import time
from target import HOME, FIT, read, digest, write
from contour_layers import slice_data
from bind import load
from harness.patch import subset
from hinges import affected
from harness.radiance import Shade, LightRelief
from harness.surface import dot
from base import ramp


def eval_fit(model, source, mask, obs, cavity, consensus, options):
    mats = {}
    rhs = {}
    ops = {}
    # Accumulate contributions independently so the excluded view cannot
    # affect the photo-specific solve. The common base still uses all six.
    for view, field in obs.items():
        A = model.operator(field.derivative, cavity)
        ops[view] = A
        W = A.T.multiply(field.confidence * model.mass)
        mats[view] = W @ A
        rhs[view] = W @ field.residual
    summary = {}
    for view, field in obs.items():
        if consensus:
            model.slope = 0 * mats[view]
            model.rhs = np.zeros(len(model.n))
            remaining = [o for k, o in obs.items() if k != view]
            for observation in model.consensus(remaining, cavity, consensus):
                model.add(observation, cavity)
        else:
            model.slope = sum(m for k, m in mats.items() if k != view)
            model.rhs = sum(m for k, m in rhs.items() if k != view)
        motion = model.solve(mask, **options)
        prediction = ops[view] @ dot(motion, model.n)
        w = field.confidence * (mask > 0.63)
        r = field.residual
        result = {}
        for k, zone in source.items():
            use = (w > 0.10) & zone
            if use.sum() < 40:
                continue

            def rms(a):
                return np.sqrt(np.average(a[use] ** 2, weights=w[use]))

            def error(a):
                return float(np.average(abs(a[use]), weights=w[use]))

            before = error(r)
            after = error(r - prediction)
            ncc = np.average((prediction * r)[use], weights=w[use]) / max(
                1e-8, rms(r) * rms(prediction)
            )
            result[k] = dict(
                count=int(use.sum()),
                before=before,
                after=after,
                ratio=after / before,
                correlation=float(ncc),
                lower=error(r - 0.45 * prediction) / before,
                higher=error(r - 1.6 * prediction) / before,
            )
        summary[view] = result
    return summary


def run(label, cases):
    t0 = time.monotonic()
    data = read(HOME / cases[0] / "photo.json")
    common = data["options"]
    src = HOME / common["source"]
    fit, _ = load()
    v, idx, q, free, layers = slice_data(src, common["level"], fit.space)
    rig = dict(np.load(src / "joints.npz"))
    hinge = ramp(0.161, 0.091, affected(v, rig))
    free *= hinge
    pick, quad = subset(q, free > 0.0001, 4)
    base = v[pick]
    model = LightRelief(base, quad)
    zones = {"knees": base[:, 1] < 0.73, "elbows": base[:, 1] > 0.73}
    result = {}
    for case in cases:
        row = read(HOME / case / "photo.json")
        opts = row["options"]
        cache = HOME / "lights" / opts["cache"]
        if row["measurements"]["source"]["mesh"] != digest(
            src / f"level{common['level']}.npz"
        ):
            raise ValueError("Check base")
        obs = {}
        for view in FIT:
            path = cache / (view + ".npz")
            if digest(path) != row["measurements"]["sha"][view]:
                raise ValueError("Changed optical observation")
            with np.load(path) as c:
                w = (
                    c["confidence"][pick]
                    * np.clip(c["facing"][pick], 0, 1) ** opts["power"]
                )
                obs[view] = Shade(c["derivative"][pick], c["residual"][pick], w)
        trial = eval_fit(
            model,
            zones,
            free[pick],
            obs,
            opts["cavity"],
            opts.get("consensus", 0.0),
            dict(
                radius=opts["radius"] * 0.001,
                tension=opts["tension"],
                bend=opts["bend"],
                amplitude=opts["scale"],
                cap=opts["cap"] * 0.001,
            ),
        )
        result[case] = trial
        for key in zones:
            rows = [r[key] for r in trial.values() if key in r]
            metrics = {
                k: round(float(np.mean([a[k] for a in rows])), 4)
                for k in ("ratio", "correlation", "lower", "higher")
            }
            print(case, key, metrics, len(rows), flush=True)
    write(
        HOME / "review" / (label + ".json"),
        dict(seconds=time.monotonic() - t0, measurements=result),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("cases", nargs="+")
    cli.add_argument("--label", default="leave-one-out")
    run(**vars(cli.parse_args()))
