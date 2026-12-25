"""Change only in-between expression paths and leave the rest of the rig locked."""

import argparse
from itertools import combinations
from types import SimpleNamespace
from time import monotonic
import numpy as np
from bind107 import Stage
from trace107 import load, masks, forbidden, tally
from clear107 import metric, chord
from inspection.contacts import Contacts
from harness.articulated_contact import restrict, Cuts, witnesses
from data107 import valid, write, digest, OUT


def controls(stage):
    names = stage.doc["report"]["channels"]
    tags = [n[0] for n in names if len(n) == 1 and n[0].startswith("Detail ")]
    acts = {k: stage.F[:, names.index([k])] for k in tags}
    extra = []
    values = []
    for a, b in combinations(tags, 2):
        v = 4.0 * acts[a] * acts[b]
        if v.max() < 1.0e-5:
            continue
        if [a, b] in names:
            raise ValueError("Check existing pair channels")
        extra.append([a, b])
        values.append(v)
    F = np.array(values).T
    # Replace each diagonal 4u(1-u) by the residual after removing
    # its pair terms. In a pure blend only its own pair remains active.
    diag = [names.index([k, k]) for k in tags]
    W = np.array([[float(k in row) for k in tags] for row in extra])
    columns = np.column_stack([stage.F[:, diag] - F @ W, F])
    locked = [
        i
        for i, k in enumerate(stage.names)
        if k == "rest" or k.startswith(("target/", "control/", "partial/", "path/"))
    ]
    if np.max(abs(columns[locked])) > 1.0e-6:
        raise ValueError("Nonzero at protected state")
    columns[abs(columns) < 1.0e-10] = 0.0
    return extra, F, columns, diag, W


def snapshot(s, i, Y, coeff, data):
    name = s.names[i]
    p = s.position(i)
    org = s.position(i, data)
    w = coeff[i]
    shift = np.tensordot(w, Y, axes=(0, 0))
    return SimpleNamespace(name=name, ref=org, actual=p + s.op @ shift)


def outer(stage, contact, p, prior, pairs):
    """Choose the external side of the rigid row before finding a plane."""
    tags = contact[pairs]
    skin = tags == 1
    dental = np.isin(tags, (5, 6, 8, 9))
    use = skin.any(1) & dental.any(1)
    if not use.any():
        return prior
    tri = stage.m["tri"]
    # One common displacement for all affected skin prevents an
    # ambiguous choice where two arches are met at the same time.
    crowns = np.unique(tri[contact == 5])
    arc = p[crowns]
    centre = np.median(arc, axis=0)
    centre[2] = np.quantile(arc[:, 2], 0.84) - np.ptp(arc[:, 0]) * 0.52
    ids = np.unique(tri[pairs[use][skin[use]]])
    ray = p[ids] - centre
    if np.min(ray[:, 2]) <= 0.0:
        raise ValueError("Check ambiguous posterior contact")
    ray[:, 1] = 0.0
    ref = prior.copy()
    ref[ids] = p[ids] + ray * (4.0 / np.linalg.norm(ray, axis=1))[:, None]
    return ref


def check(s, active, coeff, Y, data, margin, cycles=8, sweep=True, external=True):
    t = s.m["tri"]
    part = masks(s.m)
    calls = []
    status = {}
    cache = {}

    def point(j):
        if j not in cache:
            cache[j] = snapshot(s, j, Y, coeff, data)
        return cache[j]

    schedule = SimpleNamespace(F=coeff, op=s.op)
    with Contacts(s.m["rest"], t) as tree:
        for i in active:
            point_i = point(i)
            p = point_i.actual
            ref = point_i.ref
            pairs = forbidden(tree.pairs(p), part)
            hits = {}
            if len(pairs):
                hits = tally(pairs, part)
                for rigid in (True, False):
                    subset = pairs[np.isin(part[pairs], (5, 6, 8, 9)).any(1) == rigid]
                    if not len(subset):
                        continue
                    parent = (
                        outer(s, part, p, ref, subset) if external and rigid else ref
                    )
                    calls.append(
                        witnesses(
                            parent,
                            p,
                            coeff[i],
                            t,
                            subset,
                            s.op,
                            margin=margin,
                            iterations=cycles,
                        )
                    )
            if (
                sweep
                and i > 0
                and point_i.name.startswith("take/")
                and s.names[i - 1].startswith("take/")
            ):
                other = point(i - 1)
                cross = forbidden(tree.pairs(other.actual, p), part)
                if len(cross):
                    hits.update(
                        {"sweep/" + k: n for k, n in tally(cross, part).items()}
                    )
                    for rigid in (True, False):
                        subset = cross[
                            np.isin(part[cross], (5, 6, 8, 9)).any(1) == rigid
                        ]
                        if not len(subset):
                            continue
                        parent = [
                            (
                                outer(s, part, q.actual, q.ref, subset)
                                if external and rigid
                                else q.ref
                            )
                            for q in (other, point_i)
                        ]
                        calls.extend(
                            chord(
                                parent,
                                [other.actual, p],
                                schedule,
                                i,
                                t,
                                subset,
                                margin,
                                cycles,
                                False,
                            )
                        )
            if hits:
                status[point_i.name] = hits
            cache.pop(i - 1, None)
    return status, calls


def run(
    tag,
    src,
    base="shade1",
    targets=("travel6", "travel7", "travel8"),
    smooth=10.0,
    bend=3.0,
    margin=0.12,
    slack=0.00008,
    rounds=10,
    cap=180,
    gate=False,
    prior_side=False,
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    stages = [Stage(src, x) for x in targets]
    first = stages[0]
    prior, orig = load(base, "bind")
    if prior["report"]["channels"] != first.doc["report"]["channels"] or any(
        not np.array_equal(first.model[k], orig[k])
        for k in ["coeff", "dental", "indices"]
    ):
        raise ValueError("Changing controls or rigid geometry")
    extra, F, columns, diag, W = controls(first)
    names = first.doc["report"]["channels"]
    D = first.model["shape"]
    parent = orig["shape"]
    Y = np.zeros((columns.shape[1],) + D.shape[1:])
    K, _ = metric(first, smooth, bend)
    affected = (first.F[:, np.any(np.abs(D - parent) > 0.0, axis=(1, 2))] != 0).any(
        1
    ) | np.any(columns != 0, axis=1)
    transition = np.array(
        [
            i > 0 and s.startswith("take/") and first.names[i - 1].startswith("take/")
            for i, s in enumerate(first.names)
        ]
    )
    # Both sides of a transition matter. A protected endpoint can be
    # the end of a changed interval despite having zero response.
    idx = np.flatnonzero(affected | (transition & np.roll(affected, 1))).tolist()
    active = [idx for _ in stages]
    done = False
    history = []
    for j in range(rounds + 1):
        causes = {}
        pending = []
        retry = []
        tested = sum(map(len, active))
        for st, indices in zip(stages, active, strict=True):
            if not indices:
                retry.append([])
                continue
            status, violations = check(
                st, indices, columns, Y, parent, margin, external=not prior_side
            )
            causes[st.tag] = status
            pending.extend(violations)
            retry.append([st.names.index(n) for n in status])
        step = dict(tested=tested, cases=causes)
        history.append(step)
        print(
            j,
            "cases",
            list(map(len, retry)),
            "of",
            tested,
            "rows",
            sum(len(c.floor) for c in pending),
            round(monotonic() - tick, 2),
            flush=True,
        )
        if not pending and tested == len(stages) * len(idx):
            done = True
            break
        if j == rounds:
            break
        if pending:
            q = Cuts.stack(pending)
            use = np.flatnonzero(np.max(abs(q.poses), axis=0) > 1.0e-10)
            if not len(use):
                raise ValueError("Attempted to change an endpoint")
            A = Cuts(q.operator, q.directions, q.poses[:, use], q.floor)
            update, log = restrict(A, np.eye(len(use)), K, slack=slack, maxiter=cap)
            step["solve"] = log
            if log["peak"] > 6.0:
                print("rejected update", log["peak"], log["shortfall"], flush=True)
                break
            Y[use] += update
            print(
                "correction",
                round(log["peak"], 3),
                "error",
                round(log["shortfall"][-1], 5),
                flush=True,
            )
        active = (
            retry
            if pending and j % 5 != 4 and j + 1 < rounds
            else [idx for _ in stages]
        )
    diag_steps = Y[: len(diag)]
    changed = D.copy()
    changed[diag] += diag_steps
    pair = Y[len(diag) :] - np.einsum("ij,jkl->ikl", W, diag_steps)
    keep = np.linalg.norm(pair.reshape(len(extra), -1), axis=1) > 1.0e-8
    add = [k for k, m in zip(extra, keep, strict=True) if m]
    U = np.concatenate([changed, pair[keep]])
    weights = np.column_stack([first.F, F[:, keep]])
    direct = columns @ Y.reshape(len(Y), -1)
    replay = weights @ U.reshape(len(U), -1) - first.F @ D.reshape(len(D), -1)
    if np.max(abs(direct - replay)) > 1.0e-7:
        raise ValueError("Pair terms changed the fit")
    peak = float(np.linalg.norm(direct.reshape(len(columns), -1, 3), axis=2).max())
    np.savez_compressed(out / "bind.npz", **dict(first.model, shape=U, coeff=weights))
    options = dict(
        targets=targets,
        smooth=smooth,
        bend=bend,
        margin=margin,
        slack=slack,
        rounds=rounds,
        cap=cap,
        prior_side=prior_side,
    )
    details = dict(
        base=base,
        base_sha=digest(OUT / base / "bind.json"),
        history=history,
        active=len(idx),
        peak=peak,
        names=add,
        options=options,
        passed=done,
        seconds=round(monotonic() - tick, 2),
    )
    write(
        out / "bind.json",
        dict(
            first.doc,
            parent=src,
            parent_sha=digest(OUT / src / "bind.json"),
            between=details,
            report=dict(first.doc["report"], channels=names + add),
            file=digest(out / "bind.npz"),
        ),
    )
    print(tag, done, len(add), round(peak, 4), details["seconds"], flush=True)
    if gate and not done:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("src")
    cli.add_argument("--base", default="shade1")
    cli.add_argument("--targets", nargs="+", default=["travel6", "travel7", "travel8"])
    cli.add_argument("--gate", action="store_true")
    cli.add_argument("--prior-side", action="store_true")
    for k, v in dict(
        smooth=10.0, bend=3.0, margin=0.12, slack=0.00008, rounds=10, cap=180
    ).items():
        cli.add_argument("--" + k, type=type(v), default=v)
    run(**vars(cli.parse_args()))
