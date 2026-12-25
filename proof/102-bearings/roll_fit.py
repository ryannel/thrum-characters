"""One closure field and one correction along its release. Local rig data only."""

import argparse
from time import monotonic
from dataclasses import asdict
import numpy as np
from oral_stack import Stack, identity
from lip_rings import BOOTH
from target import read, write, HOME, SUBJECT
from cache100 import valid
from correspond import BASE, checksum
from harness.lip_roll import roll, Release
from harness.sliding_contact import DrivenBounds, Projection
from harness.contour_fit import cuts
from inspection.contacts import classify, by_type


def rest(s):
    if s.level != 0:
        raise ValueError("Need the unsmoothed cage")
    n = s.op.shape[1]
    ids = s.ix[: s.op.shape[0]]
    if not np.all((s.op @ np.arange(n)) == ids) or not np.isin(BOOTH, ids).all():
        raise ValueError("Check skin correspondence")
    p = np.zeros((n, 3))
    j = next(
        i for i, (k, state) in enumerate(s.states) if k == "stock/rest" and not state
    )
    p[ids] = s.samples[j, : len(ids)]
    return p, s.ix[s.t[s.r == 0]]


def closure(src, states, rate, smooth=False, exponent=1.0):
    recipes = read(HOME / valid(src) / "recipes.json")["actions"]
    controls = {k for _, state in states for k in state}
    release = Release.from_actions(
        controls, recipes, rate, smooth=smooth, exponent=exponent
    )
    for act, r in recipes.items():
        w, t = release.weights(r["controls"])
        if w != float(r["sealed"]) or t != 0.0:
            raise ValueError("Check pose response " + act)
    return release


def check(s, release, d, q, select=None):
    """Use exactly the cached stencil of this level. No raster proxy for contacts."""
    shift = s.op @ d
    bend = s.op @ q
    for i, (name, controls) in enumerate(s.states):
        if select is not None and (s.level, name) not in select:
            continue
        w, t = release.weights(controls)
        if w == 0.0:
            continue  # Original verified stack is identical at zero.
        v = s.samples[i].astype(float)
        v[: len(shift)] += w * shift + t * bend
        bad = classify(s.r, s.tree.pairs(v))[0]
        if len(bad):
            yield i, name, w, t, bad


def solve(
    stacks,
    release,
    angle=73.0,
    width=5.0,
    compression=0.72,
    end=1.04,
    margin=0.015,
    limit=0.78,
    rounds=16,
    pressure=False,
    follow=False,
    track=False,
    overlap=0.0,
):
    p, skin = rest(stacks[0])
    d = roll(p, BOOTH, angle=angle, width=width, compression=compression, end=end)
    note = None
    if pressure:
        from press_fit import contact

        anchors = ()
        if follow:
            anchors = [
                roll(
                    p,
                    BOOTH,
                    angle=angle * scale,
                    width=width,
                    compression=compression,
                    end=end,
                )
                for scale in (1.0, 0.9, 0.75, 0.5, 0.25)
            ]
        d, note = contact(
            stacks,
            p,
            skin,
            d,
            release,
            anchors=anchors,
            overlap=overlap,
            rounds=5 if overlap else 3,
        )
    mid = (
        roll(
            p,
            BOOTH,
            angle=angle * 0.5,
            width=width,
            compression=0.5 * (1.0 + compression),
            end=end,
        )
        - 0.5 * d
    )
    mobile = np.zeros(len(d), bool)
    band = np.asarray(BOOTH)
    mobile[band[:, :6]] = True
    mass = np.ones(len(d))
    mass[band[:, 4:]] = 5.0
    mass[band[:, 0]] = 2.0
    planes = []
    q = mid.copy()
    active = None
    phases = []
    fit_note = note
    directions = {}
    for j in range(rounds):
        errors = {}
        t0 = monotonic()
        focus = set()
        for s in stacks:
            for i, k, w, t, bad in check(s, release, d, q, select=active):
                if t < 1.0e-6:
                    raise ValueError(f"Fixed closure intersects at {s.level} {k}")
                errors[f"{s.level}/{k}"] = by_type(s.r, bad)
                focus.add((s.level, k))
                # Separation is defined on a previously verified clear pose.
                # Subtract the prescribed endpoint. Only the intermediate
                # field may absorb these rows. Rigid anatomy is fixed.
                if track and (s.level, i) not in directions:
                    for travel in (w, 0.9 * w, 0.7 * w, 0.5 * w, 0.25 * w, 0.0):
                        ref = roll(
                            p,
                            BOOTH,
                            angle=angle * travel,
                            width=width,
                            compression=1 + (compression - 1.0) * travel,
                            end=end,
                        )
                        surface = s.samples[i].astype(float)
                        surface[: s.op.shape[0]] += s.op @ ref
                        if not len(classify(s.r, s.tree.pairs(surface))[0]):
                            directions[(s.level, i)] = ref
                            break
                ref = directions[(s.level, i)] if track else np.zeros_like(d)
                v = s.samples[i].astype(float)
                v[: s.op.shape[0]] += s.op @ ref
                b = cuts(v, s.t, bad, s.op[:, mobile], margin=margin)
                floor = b.floor + b.rows @ (ref - w * d)[mobile].ravel()
                planes.append(DrivenBounds(b.rows * t, floor))
        note = dict(failed=errors, selected=len(active) if active is not None else None)
        phases.append(note)
        if errors:
            bounds = DrivenBounds.stack(planes)
            fit = Projection(
                p[None],
                skin,
                mobile,
                bounds,
                mass,
                limit=limit,
                smooth=0.31,
                penalty=(6.0, 14.0),
            )
            solution, note["projection"] = fit.solve(
                mid[None], iterations=270, initial=q[None]
            )
            q = solution[0]
        note["seconds"] = round(monotonic() - t0, 3)
        print(
            j,
            "selected",
            note["selected"],
            len(errors),
            list(errors)[:4],
            note["seconds"],
            flush=True,
        )
        if not errors and active is None:
            return d, q, phases, fit_note
        active = focus if errors else None
    raise ValueError("No verified release field")


def run(
    tag, source, stack, levels=(0, 1, 2), rate=2.8, smooth=False, exponent=1.0, **config
):
    tick = monotonic()
    if not levels or list(levels) != sorted(set(levels)) or levels[0] != 0:
        raise ValueError("Check levels")
    out = BASE / valid(tag)
    out.mkdir()
    stacks = [Stack(stack, source, j) for j in levels]
    try:
        if any(s.states != stacks[0].states for s in stacks):
            raise ValueError("Different motion samples")
        release = closure(source, stacks[0].states, rate, smooth, exponent)
        print(release.driver()[0], flush=True)
        d, q, phases, note = solve(stacks, release, **config)
        f = out / "roll.npz"
        np.savez(f, closed=d, mid=q)
        results = dict(
            source=identity(source),
            config=config,
            release=asdict(release),
            stack=stack,
            receipts=[s.receipt for s in stacks],
            states=len(stacks[0].states),
            fields=checksum(f),
            levels=list(levels),
            phases=phases,
            pressure=note,
            peak=[float(np.linalg.norm(v, axis=1).max()) for v in (d, q)],
            seconds=round(monotonic() - tick, 2),
        )
        write(out / "fit.json", results)
        print(tag, results["peak"], results["seconds"])
    finally:
        for s in stacks:
            s.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="contour3")
    cli.add_argument("--stack", default="fullmouth1")
    cli.add_argument(
        "--levels", type=int, choices=[0, 1, 2], nargs="+", default=[0, 1, 2]
    )
    cli.add_argument("--overlap", type=float, default=0.0)
    cli.add_argument("--track", action="store_true")
    cli.add_argument("--follow", action="store_true")
    cli.add_argument("--pressure", action="store_true")
    cli.add_argument("--smooth", action="store_true")
    cli.add_argument("--exponent", type=float, default=1.0)
    cli.add_argument("--rate", type=float, default=2.8)
    cli.add_argument("--end", type=float, default=1.04)
    cli.add_argument("--angle", type=float, default=73.0)
    cli.add_argument("--width", type=float, default=5.0)
    cli.add_argument("--compression", type=float, default=0.72)
    run(**vars(cli.parse_args()))
