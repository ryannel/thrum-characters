"""Use the prior's contact profile to guide one evidence-tested lower sculpt."""

import argparse
from time import monotonic
from itertools import product
import numpy as np
from origin112 import Transfer, CENTRAL, probe, cards, OUT, valid, write, digest
from fit112 import Reference, Quick, PAIRS, test, passed, install
from harness.proximal_fit import ProximalFit
from harness.proximal_shape import qualities, safe


def dist(u, v):
    # The known lower morphology supplies a prior, not a reconstruction of
    # the unseen surface. Treat distance ratios and contact height separately.
    gap = np.asarray(u["bins"][:3]) / u["height"]
    aim = np.asarray(v["bins"][:3]) / v["height"]
    return float(np.mean(abs(gap - aim)) * 10.0 + 0.25 * abs(u["z"] - v["z"]))


def pool(tx, screens, pair, prior, current):
    key = str(pair)
    old = current[key]
    goal = prior[key]
    a, b = pair
    t1, t2 = tx.ts[a], tx.ts[b]
    p = tx.base
    hold = dist(old, goal)
    base = dict(loss=hold, score=0.0, cost=hold, option=None)
    rows = [(base, np.zeros_like(p))]
    if not hold > 0.0:
        return rows
    u = ProximalFit(p, t1, t2)
    for heights, width, bias in product(
        ((0.17, 0.23), (0.16, 0.23, 0.30), (0.20, 0.25, 0.30), (0.18, 0.26, 0.34)),
        (0.018, 0.026, 0.046),
        (0.38, 0.58, 0.72, 0.95, 1.3, 1.9, 2.4),
    ):
        option = dict(heights=list(heights), width=width, bias=bias)
        d = u.solve(**option)
        q = p + d
        diag = qualities(p, q, np.vstack([t1, t2]))
        if not safe(diag):
            continue
        obs = probe(q, tx.ts, pairs=(pair,))[key]
        if (
            not obs["separable"]
            or obs["plane"] < 0.033
            or obs["bins"][0] >= old["bins"][0]
            or obs["z"] > min(0.5, old["z"] + 0.01)
        ):
            continue
        loss = dist(obs, goal)
        if loss >= hold:
            continue
        # First reject changes with no positive observation support. Recheck
        # complete material, angle, occlusion, and shape records after assembly.
        scores = np.array([v.score(d[tx.moving]) for v in screens])
        if scores[:, 0].min() < -0.0075 or (scores[:, 1] > 0.0).sum() < 2:
            continue
        gain = float(scores[:, 1].mean())
        if gain <= 0:
            continue
        cost = loss - 20.0 * gain
        row = dict(
            loss=loss,
            cost=cost,
            score=gain,
            option=option,
            quality=diag,
            probes=obs,
            deltas=scores.tolist(),
        )
        rows.append((row, d))
    return sorted(rows, key=lambda x: x[0]["cost"])


def run(tag):
    out = OUT / valid(tag)
    out.mkdir()
    t = monotonic()
    tx = Transfer()
    ref = Reference("live4", "shift1")
    if tx.seal["shape"] != ref.m.seal["geometry"] or not np.array_equal(
        ref.m.m["moving"], tx.moving
    ):
        raise ValueError("Check prior")
    try:
        screens = [Quick(ref, a, k) for a in ref.m.views for k in ref.m.views[a]]
        screens = [s for s in screens if s.fit]
        if len(screens) < 2:
            raise ValueError("Need common support")
        prior = probe(tx.original, tx.ts)
        before = probe(tx.base, tx.ts)
        all_tri = np.vstack([tx.ts[i] for i in {-1, -2, 1, 2}])
        groups = []
        for pair in PAIRS:
            opts = pool(tx, screens, pair, prior, before)
            groups.append(opts)
            print(
                pair,
                len(opts),
                opts[0][0]["option"],
                round(monotonic() - t, 2),
                flush=True,
            )
        grid = out / "grid.json"
        write(
            grid,
            dict(
                source=tx.seal,
                reference=prior,
                views=[v.k for v in screens],
                pairs=PAIRS,
                proposals=[[x for x, _ in rows] for rows in groups],
            ),
        )
        # Rank independent local trials, then re-evaluate complete solutions
        # on the nonlinear objective. Include a no-change option at each pair.
        choices = sorted(
            (sum(rows[j][0]["cost"] for j, rows in zip(ix, groups, strict=True)), ix)
            for ix in product(*(range(len(g)) for g in groups))
        )
        failures = []
        for cost, ix in choices:
            options = [g[j] for g, j in zip(groups, ix, strict=True)]
            d = np.sum([e[1] for e in options], axis=0)
            if not np.any(d):
                break
            if np.any(d[~tx.moving]) or np.any(d[tx.moving][tx.low.owners == 0]):
                raise ValueError("Outside lower crowns")
            q = tx.base + d
            quality = qualities(tx.base, q, all_tri)
            if not safe(quality):
                continue
            checks = {}
            for pitch in (0.035, 0.052):
                z = probe(q, tx.ts, pitch)
                base = probe(tx.base, tx.ts, pitch)
                if any(not v["separable"] or v["plane"] < 0.032 for v in z.values()):
                    break
                if any(
                    z[str(pair)]["bins"][0] > base[str(pair)]["bins"][0] + 0.01
                    for pair in CENTRAL
                ):
                    break
                checks[str(pitch)] = z
            if len(checks) != 2:
                continue
            after = checks["0.035"]
            print("trial", ix, cost, flush=True)
            result = test(tx, ref, q, screens)
            if not passed(result):
                failures.append(dict(index=ix, checks=result))
                continue
            cards(
                out,
                tx.ts,
                {"Before": tx.base, "Fitted": q},
                {"Before": before, "Fitted": after},
            )
            record = dict(
                source=tx.seal,
                ledger=ref.inspector.seal,
                grid=digest(grid),
                chosen=ix,
                cost=cost,
                before=before,
                checks=checks,
                trial=result,
                failed=failures,
                quality=quality,
                peak=float(np.linalg.norm(d, axis=1).max()),
                seconds=round(monotonic() - t, 2),
            )
            write(out / "decision.json", record)
            install(
                tag,
                tx,
                ref,
                q,
                dict(
                    study=tag,
                    index=ix,
                    method="differential",
                    decision=digest(out / "decision.json"),
                ),
            )
            print(tag, record["seconds"], flush=True)
            return
        write(out / "refused.json", dict(source=tx.seal, failures=failures))
        raise SystemExit("No viable contact change")
    finally:
        ref.m.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(**vars(cli.parse_args()))
