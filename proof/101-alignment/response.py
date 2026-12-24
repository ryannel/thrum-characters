"""Fit one smooth expression response to registered normal, range and movement deltas."""

from time import monotonic
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from target import HOME
from perform_views import Face
from perform import change
from interior import components
from lip_rings import BOOTH
from base import triangles, ramp
from harness.facial_relief import guides, shield
from harness.surface_response import basis, observe, solve, bounded
from installed import prepare, install
from registered import pairs


def region(rest, current, mouth, eyes):
    # The eyes, oral wall and lip edge have independent contact solves.
    # Connect to the rest of the skin across a smooth band.
    scale = float(np.linalg.norm(eyes["Left"][0] - eyes["Right"][0]) * 1.0e3 / 63.0)
    x, y, z = ((rest - mouth) / scale).T
    active = ramp(145.0, 112.0, y) * ramp(-102.0, -42.0, z) * ramp(-48.0, -9.0, y)
    bowl = cKDTree(rest[np.unique(np.array(BOOTH)[:, :5])]).query(rest)[0] / scale
    active *= ramp(4.5, 17.0, bowl)
    active *= guides(rest, eyes) * shield(current * 0.001, eyes, scale)
    return active


def trial(
    f,
    action,
    xyz,
    eyes,
    *,
    radius=9.0,
    regularity=0.48,
    amount=0.86,
    flow_gain=2.0,
    depth_gain=1.0,
    grid=2.1,
    width=516,
    views=None,
    strain=0.33,
    settling=175,
    steps=1
):
    core = len(f.rest)
    limit = f.L
    rest = limit @ f.rest
    tri = triangles(f.q)
    p = xyz[:core] + f.origin
    free = region(rest, limit @ p, f.seam, eyes)
    W, nodes = basis(rest, free, radius)
    print(action, "control points", len(nodes), "free", np.count_nonzero(free))
    reports = []
    moved = np.zeros_like(rest)
    for turn in range(steps):
        now = limit @ (p + moved)
        terms = []
        records = []
        for pair in pairs(action, angles=views, width=width):
            data = list(
                observe(
                    pair,
                    tri,
                    rest,
                    now,
                    (limit @ W).tocsr(),
                    grid=grid,
                    tracks=flow_gain > 0,
                )
            )
            terms += data
            records.append(
                dict(
                    bearing=pair.bearing,
                    hash=pair.row["sha"],
                    parent=pair.row["parent"],
                )
            )
            print(turn, pair.bearing, [len(r.b) for r in data], flush=True)
        if len(records) < 2:
            raise ValueError("Need multiple calibrated views")
        delta, report = solve(
            W,
            tri,
            p + moved,
            terms,
            regularity=regularity,
            flow_gain=flow_gain,
            depth_gain=depth_gain,
        )
        report["views"] = records
        report["strain_limit"] = strain
        if strain:
            d, diag = bounded(
                p, tri, moved + amount * delta, free, strain, iterations=settling
            )
            report["settling"] = settling
            delta = (d - moved) / amount
            report["guard"] = diag
            print(diag)
        for factor in [1.0, 0.82, 0.64, 0.48, 0.32, 0.2, 0.1, 0.0]:
            v = xyz.copy()
            v[:core] += moved + factor * amount * delta
            if not components(v, f.t, f.r)[0]:
                break
        else:
            raise ValueError("No safe solution")
        report["contact_gain"] = factor
        print("peak", round(report["peak"], 3), "scale", factor)
        moved += amount * factor * delta
        reports.append(report)
    entry = dict(
        radius=radius,
        regularity=regularity,
        amount=amount,
        flow_gain=flow_gain,
        depth_gain=depth_gain,
        grid=grid,
        width=width,
        iterations=reports,
    )
    return moved, v, entry


def run(master, label, actions, **opt):
    tick = monotonic()
    prepare(master, label, "response")
    f = Face(master, "angles")
    eyes = np.load(HOME / f.args["src"] / "blink.npz")
    rows = {}
    for k in actions:
        state = f.rec["actions"][k]["controls"]
        xyz = change(f.keys, state)
        rows[k] = trial(f, k, xyz, eyes, **opt)
    install(master, label, "response", tick, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--actions", nargs="+", default=["smile"])
    cli.add_argument("--views", nargs="+")
    for k in (
        "flow_gain",
        "depth_gain",
        "grid",
        "radius",
        "regularity",
        "amount",
        "strain",
        "settling",
        "width",
        "steps",
    ):
        cli.add_argument(
            "--" + k.replace("_", "-"),
            type=type(trial.__kwdefaults__[k]),
            default=argparse.SUPPRESS,
        )
    run(**vars(cli.parse_args()))
