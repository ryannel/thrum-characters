"""Close straight sightlines in space, then test on the complete rig."""

import argparse
from time import monotonic
import numpy as np
from pressure107 import margin_faces, Guard
from data107 import valid, write, digest, OUT
from bind107 import Stage
from clear107 import metric
from trace107 import masks, forbidden
from harness.articulated_contact import Cuts, witnesses, restrict
from inspection.lip_channels import edges, channels
from inspection.contacts import Contacts


def rays(s, p, faces, tilts, pitches, spacing, bias, phase):
    import bpy  # noqa: F401  Registers mathutils with the host interpreter.
    from mathutils.bvhtree import BVHTree

    q = np.ascontiguousarray(p - s.m["anchor"])
    t = s.m["tri"]
    part = s.m["part"]
    tree = BVHTree.FromPolygons(q.tolist(), t.tolist(), all_triangles=True)
    stats = []
    rows = []
    for yaw in tilts:
        c = channels(q, *faces, yaw, pitches, step=spacing, margin=0.15 + phase)
        good = np.flatnonzero(c.width > 1.0e-5)
        if not len(good):
            continue
        targets = []
        phi = np.deg2rad(yaw)
        ex = np.array([np.cos(phi), 0.0, -np.sin(phi)])
        front = np.cross(ex, c.direction[good])
        A = c.superior[good] @ q
        B = c.inferior[good] @ q
        for i, k in enumerate(good):
            # Aim through the measured opening from the outside.
            # Ignore an apparent channel if cheek or skin covers it.
            reason = None
            for delta in [0.0, -0.35, 0.35]:
                center = 0.5 * (A[i] + B[i]) + delta * c.width[k] * c.direction[k]
                _, _, hit, _ = tree.ray_cast(
                    center + 100.0 * front[i], -front[i], 140.0
                )
                if hit is not None and part[hit] >= 5:
                    reason = int(part[hit])
                    break
            if reason is None:
                continue
            targets.append(k)
            stats.append(
                [
                    float(yaw),
                    float(c.pitch[k]),
                    float(c.x[k]),
                    float(c.width[k]),
                    reason,
                ]
            )
        if targets:
            op = (c.superior[targets] - c.inferior[targets]) @ s.op
            rows.append(
                Cuts(
                    op,
                    -c.direction[targets],
                    np.ones((len(targets), 1)),
                    c.width[targets] + bias,
                )
            )
    return rows, stats


def solve(stages, steps, bias, maxpitch, spacing, slack, samples):
    idx = [stages[0].names.index(k) for k in ["rest", "target/sad", "target/seal"]]
    K, _ = metric(stages[0], 6.0, 2.0)
    pairs = {s.level: tuple(edges(t) for t in margin_faces(s)) for s in stages}
    base = {(s.level, i): s.position(i) for s in stages for i in idx}
    W = stages[0].F[:, -2]
    if not np.all(W[idx] == 1.0):
        raise ValueError("Check closure weights")
    guard = Guard(stages[0], W)
    cuts = []
    trees = {}
    D = np.zeros((1, K.shape[0], 3))
    history = []
    try:
        for s in stages:
            trees[s.level] = Contacts(s.m["rest"], s.m["tri"])
        for j in range(steps + 1):
            log = {}
            phase = (j * 0.61803398875) % 1
            added = []
            for s in stages[1:]:
                tilts = np.linspace(-73.0, 73.0, samples) + (phase - 0.5) * 5.0
                pitch = np.arange(-maxpitch, 46.0, 2.0)
                for i in idx:
                    p = base[s.level, i] + s.op @ D[0]
                    extra, w = rays(
                        s,
                        p,
                        pairs[s.level],
                        tilts,
                        pitch,
                        spacing,
                        bias,
                        phase * spacing,
                    )
                    log[f"{s.level}/{s.names[i]}"] = w
                    for row in extra:
                        row.floor += row.evaluate(D)
                    added.extend(extra)
            history.append(dict(rays=log))
            print(
                j,
                "rays",
                [len(v) for v in log.values()],
                "peak",
                round(max([0.0] + [q[3] for v in log.values() for q in v]), 4),
                flush=True,
            )
            if j == steps:
                break
            if not added:
                if j >= 2 and not any(history[-2]["rays"].values()):
                    break
                continue
            cuts.extend(added)
            repeats = []
            for _ in range(44):
                patch, report = restrict(
                    Cuts.stack(cuts), np.eye(1), K, slack=slack, maxiter=300
                )
                new = []
                for s in stages:
                    tri = s.m["tri"]
                    part = masks(s.m)
                    for i in idx:
                        old = base[s.level, i]
                        now = old + s.op @ patch[0]
                        hits = forbidden(trees[s.level].pairs(now), part)
                        if len(hits):
                            c = witnesses(
                                old, now, np.ones(1), tri, hits, s.op, margin=0.025
                            )
                            c.floor += c.evaluate(patch)
                            new.append(c)
                new.extend(guard.cuts(patch, True, 0.018))
                repeats.append(dict(**report, hit=sum(len(a.floor) for a in new)))
                if not new:
                    break
                cuts.extend(new)
            else:
                raise ValueError("No clear update")
            history[-1].update(solve=repeats)
            print(
                "attempts",
                len(repeats),
                "peak",
                round(report["peak"], 3),
                "unresolved",
                round(report["shortfall"][-1], 4),
                flush=True,
            )
            D = patch
    finally:
        guard.close()
        for t in trees.values():
            t.close()
    return D, history


def run(
    tag,
    src="press2",
    targets=("travel6", "travel7", "travel8"),
    steps=5,
    bias=0.055,
    maxpitch=63.0,
    spacing=0.18,
    slack=0.0005,
    samples=17,
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    stages = [Stage(src, t) for t in targets]
    first = stages[0]
    if [q.level for q in stages] != [0, 1, 2] or first.doc["report"]["channels"][
        -2
    ] != ["Corrective wet lip roll"]:
        raise ValueError("Require the pressure carrier")
    options = dict(
        steps=steps,
        bias=bias,
        maxpitch=maxpitch,
        spacing=spacing,
        slack=slack,
        samples=samples,
    )
    D, h = solve(stages, **options)
    data = first.model
    U = data["shape"].copy()
    U[-2] += D[0]
    np.savez_compressed(out / "bind.npz", **dict(data, shape=U))
    result = dict(options=options, history=h, seconds=round(monotonic() - tick, 2))
    write(
        out / "bind.json",
        dict(
            first.doc,
            parent=src,
            parent_sha=digest(OUT / src / "bind.json"),
            channels3d=result,
            file=digest(out / "bind.npz"),
        ),
    )
    print(tag, result["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--src", default="press2")
    cli.add_argument("--targets", nargs="+", default=["travel6", "travel7", "travel8"])
    for k, v in dict(
        steps=5, bias=0.055, maxpitch=63.0, spacing=0.18, slack=0.0005, samples=17
    ).items():
        cli.add_argument("--" + k, type=type(v), default=v)
    run(**vars(cli.parse_args()))
