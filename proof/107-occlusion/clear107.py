"""Remove sampled tissue crossings with one editable set of pose fields."""

from time import monotonic
import argparse
import numpy as np
from bind107 import Stage
from data107 import valid, write, read, digest, OUT
from trace107 import masks, forbidden, tally
from harness.articulated_contact import Cuts, witnesses, material_kernel, restrict
from inspection.contacts import Contacts
from harness.separation import axes


def chord(ref, now, stage, i, tri, hits, margin, iterations, all_pairs):
    u, v = tri[hits].transpose(1, 0, 2)
    a, b = now
    grid = np.linspace(0.0, 1.0, 33)
    gap = []
    for t in grid:
        x = (1.0 - t) * a[u] + t * b[u]
        y = (1.0 - t) * a[v] + t * b[v]
        gap.append(axes(x, y)[1])
    steps = np.argmin(gap, axis=0)
    out = []
    for j in np.unique(steps):
        t = grid[j]
        current = a * (1.0 - t) + b * t
        parent = ref[0] * (1.0 - t) + ref[1] * t
        control = stage.F[i - 1] * (1.0 - t) + stage.F[i] * t
        out.append(
            witnesses(
                parent,
                current,
                control,
                tri,
                hits[steps == j],
                stage.op,
                margin=margin,
                iterations=iterations,
                all_pairs=all_pairs,
            )
        )
    return out


def approach(stage, i, D, tri, pairs):
    """Last tested clear pose on the same path for each colliding pair.

    Reaching between the teeth can already fail on the baseline. A
    separating normal from the unmodified model at that same fraction
    is then undefined. Follow the proposed pose backwards to a tested
    predecessor where all the named pairs were disjoint.
    """
    prefix = stage.names[i].rsplit("/", 1)[0] + "/"
    at = stage.names.index("rest")
    a, b = tri[pairs].transpose(1, 0, 2)
    for j in range(i - 1, -1, -1):
        if not stage.names[j].startswith(prefix):
            break
        q = stage.position(j, D)
        if np.min(axes(q[a], q[b])[1]) > 1.0e-5:
            return q
    return stage.position(at, D)


def sample(stage, D, indices, margin, iterations=9, all_pairs=False, sweep=False):
    m = stage.m
    tri = m["tri"]
    part = masks(m)
    stats = {}
    pairs = []
    with Contacts(m["rest"], tri) as tree:
        for i in indices:
            p = stage.position(i, D)
            hits = forbidden(tree.pairs(p), part)
            desc = tally(hits, part) if len(hits) else {}
            old = m["rest"] + m["d"][i]
            if len(hits):
                if stage.names[i].startswith("path/"):
                    old = approach(stage, i, D, tri, hits)
                pairs.append(
                    witnesses(
                        old,
                        p,
                        stage.F[i],
                        tri,
                        hits,
                        stage.op,
                        margin=margin,
                        iterations=iterations,
                        all_pairs=all_pairs,
                    )
                )
            if (
                sweep
                and i > 0
                and stage.names[i].startswith("take/")
                and stage.names[i - 1].startswith("take/")
            ):
                q = stage.position(i - 1, D)
                clash = forbidden(tree.pairs(q, p), part)
                if len(clash):
                    desc.update({"path/" + k: v for k, v in tally(clash, part).items()})
                    pairs.extend(
                        chord(
                            [m["rest"] + m["d"][i - 1], old],
                            [q, p],
                            stage,
                            i,
                            tri,
                            clash,
                            margin,
                            iterations,
                            all_pairs,
                        )
                    )
            if desc:
                stats[stage.names[i]] = desc
    return stats, pairs


def save(out, stage, D, history, options, seconds):
    data = dict(stage.model, shape=D)
    np.savez_compressed(out / "bind.npz", **data)
    write(
        out / "bind.json",
        dict(
            stage.doc,
            parent=stage.src,
            parent_sha=digest(OUT / stage.src / "bind.json"),
            revision=dict(settings=options, history=history, seconds=seconds),
            file=digest(out / "bind.npz"),
        ),
    )


def metric(first, smooth=5.0, bend=1.0, pose=12.0):
    soft = first.model["soft"]
    t = first.m["tri"]
    tri = t[np.all(t < len(soft), axis=1)]
    if not np.array_equal(soft, np.arange(len(soft))):
        raise ValueError("Check mouth vertex order")
    K = material_kernel(
        first.m["rest"][soft], tri, first.model["active"], smooth=smooth, bend=bend
    )
    f = first.F
    pr = np.eye(f.shape[1]) + pose * (f.T @ f) / len(f)
    return K, pr


def run(
    tag,
    src,
    targets=("travel3",),
    rounds=6,
    margin=0.07,
    iterations=9,
    smooth=5.0,
    bend=1.0,
    pose=12.0,
    cap=100,
    full=False,
    sweep=False,
    lock=False,
    quick=False,
    all_pairs=False,
    slack=0.0005,
    gate=False,
):
    opts = dict(
        targets=targets,
        rounds=rounds,
        margin=margin,
        iterations=iterations,
        smooth=smooth,
        bend=bend,
        pose=pose,
        cap=cap,
        full=full,
        sweep=sweep,
        lock=lock,
        quick=quick,
        all_pairs=all_pairs,
        slack=slack,
    )
    out = OUT / valid(tag)
    out.mkdir()
    t0 = monotonic()
    prior = read(OUT / valid(src) / "bind.json")
    first = Stage(src, prior["travel"])
    stages = [first if key == first.tag else Stage(src, key) for key in targets]
    D = first.model["shape"].copy()
    K, pr = metric(first, smooth, bend, pose)
    if sweep and not full:
        raise ValueError("Check sweep includes all playback frames")
    if lock:
        q = first.F[
            [
                i
                for i, n in enumerate(first.names)
                if n == "rest" or n.startswith("target/")
            ]
        ]
        pr += 1.0e6 * (q.T @ q)
    print(tag, "ready", round(monotonic() - t0, 2), flush=True)
    names = first.names
    all_idx = [
        i
        for i, n in enumerate(names)
        if (full or not n.startswith("take/"))
        and (
            not quick
            or i < 22
            or n.startswith(("control/jaw", "partial/jaw", "control/tongue"))
        )
    ]
    stages_active = [all_idx] * len(stages)
    history = []
    done = False
    for j in range(rounds + 1):
        restart = not any(stages_active)
        if restart:
            stages_active = [all_idx] * len(stages)
        cutrows = []
        failed = []
        step = {}
        tested = 0
        for st, indices in zip(stages, stages_active, strict=True):
            tested += len(indices)
            stats, cuts = sample(
                st,
                D,
                indices,
                margin,
                iterations=iterations,
                all_pairs=all_pairs,
                sweep=sweep,
            )
            cutrows.extend(cuts)
            failed.append([st.rec["states"][n]["index"] for n in stats])
            step[st.tag] = stats
        count = sum(len(x) for x in failed)
        print(
            j,
            "cases",
            count,
            "of",
            tested,
            "rows",
            sum(len(c.floor) for c in cutrows),
            round(monotonic() - t0, 2),
            flush=True,
        )
        record = dict(tested=tested, failed=count, cases=step)
        history.append(record)
        if not count:
            if tested == len(all_idx) * len(stages):
                done = True
                break
            stages_active = failed
            continue
        if j == rounds:
            break
        q = Cuts.stack(cutrows)
        inc, trace = restrict(q, pr, K, slack=slack, maxiter=cap)
        record["solve"] = trace
        D += inc
        print(
            "correction",
            round(trace["peak"], 3),
            "shortfall",
            np.round(trace["shortfall"], 4).tolist(),
            round(monotonic() - t0, 2),
            flush=True,
        )
        stages_active = (
            failed if j + 1 < rounds and j % 4 != 3 else [all_idx] * len(stages)
        )
    save(out, first, D, history, opts, round(monotonic() - t0, 2))
    print(tag, done, round(monotonic() - t0, 2), flush=True)
    if gate and not done:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("src")
    cli.add_argument("--targets", nargs="+", default=["travel3"])
    for key, value in dict(
        rounds=6,
        iterations=9,
        cap=100,
        margin=0.07,
        smooth=5.0,
        bend=1.0,
        pose=12.0,
        slack=0.0005,
    ).items():
        cli.add_argument("--" + key, type=type(value), default=value)
    for key in ["full", "quick", "all-pairs", "gate", "sweep", "lock"]:
        cli.add_argument("--" + key, action="store_true")
    run(**vars(cli.parse_args()))
