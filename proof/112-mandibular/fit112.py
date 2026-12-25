"""Fit independent lower crown bearings while protecting the complete visible rig."""

import argparse
import hashlib
from dataclasses import asdict
from itertools import product
from time import monotonic
import numpy as np
from origin112 import Transfer, CENTRAL, probe, cards, OUT, valid, write, digest
from ablate112 import options
from forms111 import Reference, refusal, measure, ARCH
from trace107 import tally
from harness.opposing_arch import Bearing, Opponent
from cache100 import read
from raster import raster
from inspection.linear_visibility import Budget


class Quick:
    def __init__(self, ref, a, k):
        m = ref.m
        v = m.views[a][k]
        p = ref.positions[a]
        self.k = a + "/" + k
        self.c = c = v.frame
        sel = np.isin(m.part, (6, 9))
        index = np.full(len(p), -1)
        j = m.m["teeth"][m.m["moving"]]
        index[j] = np.arange(len(j))
        self.t = index[m.t[sel]]
        if self.t.min() < 0:
            raise ValueError("Check jaw")
        self.lower = m.part[sel] == 6
        self.pts = p[j]
        self.R = m.m["R"][m.s.names.index("target/" + a)]
        z = v.shell["depth"]
        self.depth = np.maximum(
            raster(c.project(p), m.t[~sel], *c.shape)[2],
            np.where(v.shell["part"] > 0, z / (1 - c.lens.inverse * z), -1.0e4),
        )
        self.base = self.draw(np.zeros_like(self.pts))
        if not np.array_equal(self.base, ref.baseline[a][k]["labels"] == 3):
            raise ValueError("Check isolation")
        self.core, self.likely, self.possible = [
            v.z["lower_teeth_" + s] for s in ("core", "likely", "possible")
        ]
        self.fit = None
        if self.core.any() and "lower_teeth" not in v.exclude:
            self.fit = Budget.from_masks(self.base, self.core, self.possible)
            self.n = int(self.base.sum() + self.likely.sum())
            self.u = int((self.base & self.likely).sum())

    def draw(self, d):
        h, b, z = raster(self.c.project(self.pts + d @ self.R), self.t, *self.c.shape)
        return (h >= 0) & (z > self.depth) & self.lower[h]

    def score(self, d):
        x = self.draw(d)
        ids = x ^ self.base
        inc = x[ids].astype(np.int32) * 2 - 1
        z = int(inc.sum())
        g = int((inc * np.where(inc > 0, self.core[ids], self.possible[ids])).sum())
        l = int((inc * self.likely[ids]).sum())
        diff = 2.0 * (self.u + l) / (self.n + z) - 2.0 * self.u / self.n
        b = self.fit
        # Use the guaranteed change for negative steps, clipping a positive
        # lower numerator to zero before dividing by the smallest denominator.
        worst = min(0.0, 2.0 * g - (b.most if z > 0 else b.least) * z) / (
            b.total + b.minimum + z
        )
        return [worst, diff]


PAIRS = CENTRAL[1:4]


def poses(tx, ref, trial):
    d = (trial - tx.base)[tx.moving]
    m = ref.m
    for a, v in ref.positions.items():
        i = m.s.names.index("target/" + a)
        q = v.copy()
        q[m.m["teeth"][tx.moving]] += d @ m.m["R"][i]
        yield a, q


def test(tx, ref, p, quick=()):
    m = ref.m
    record = {}
    for a, q in poses(tx, ref, p):
        hits = m.hits(q)
        numbers, merit = measure(m, a, q, ref.baseline[a], ref.slot)
        bad = refusal(numbers, tolerance=0.008, identity=0.008)
        ref.inspector.a = a
        desk = ref.inspector.reject(q, ref.slot)
        record[a] = dict(
            measures=numbers,
            merit=merit,
            contact=len(hits),
            classes=tally(hits, m.part) if len(hits) else {},
            deny=bad,
            desk=desk,
        )
        print(a, len(hits), round(merit, 5), bad, desk, flush=True)
    for view in quick:
        a, k = view.k.split("/")
        r = record[a]["measures"][k]["regions"]["lower_teeth"]
        floor, gain = view.score((p - tx.base)[tx.moving])
        if floor > r["lower"] + 1.0e-6 or abs(gain - r["likely"]) > 1.0e-6:
            raise ValueError(("Approximation mismatch", view.k, floor, gain, r))
    return record


def passed(check):
    return not any(r["contact"] or r["deny"] or r["desk"] for r in check.values())


def sweep():
    for a, b, exact, depth, pivot, t, u in product(
        (0.45, 0.55, 0.7, 0.85, 1.0),
        (0.6, 0.75, 0.85, 1.0),
        (True, False),
        (0.25, 1.8),
        (0.0, 1.0),
        (0.0, 0.015, 0.03, 0.045, 0.06),
        (0.0, 0.015, 0.03, 0.045),
    ):
        yield Bearing(a, b, t, u, pivot, depth, exact)


def compare(tx, ref, solver):
    items = {}
    for name, p, x, h in options(tx):
        if name in ("Current", "No incisor turn", "Shared 50", "Lower 50"):
            items[name] = p
    for title, b in [
        ("Turn around centres", Bearing(0.5, 0.5, exact=True)),
        ("Centre only", Bearing(0.5, 1.0, exact=True)),
    ]:
        p = tx.base.copy()
        p[tx.moving] = solver.solve(b)[0]
        items[title] = p
    data = {}
    for k, p in items.items():
        print(k, flush=True)
        checks = test(tx, ref, p)
        data[k] = dict(
            checks=checks,
            passed=passed(checks),
            probes=probe(p, tx.ts),
            peak=float(np.linalg.norm(p - tx.base, axis=1).max()),
        )
    return data, items


def probes(q):
    r = [q[str(pair)] for pair in PAIRS]
    if not all(t["separable"] for t in r):
        raise ValueError("Check neighbour gaps")
    return np.array([t["bins"][0] for t in r]), np.array([t["z"] for t in r])


def search(tx, ref, solver, margin=0.0075):
    screens = [Quick(ref, a, k) for a in ref.m.views for k in ref.m.views[a]]
    screens = [s for s in screens if s.fit]
    first = [s for s in screens if s.k.startswith("smile/")]
    rest = [s for s in screens if s not in first]
    if min(len(first), len(rest)) < 2:
        raise ValueError("Insufficient independent views")
    best = probe(tx.base, tx.ts)
    g0, _ = probes(best)
    keep = []
    counts = dict(offered=0, smile=0, anatomy=0, other=0)
    cache = set()
    for b in sweep():
        counts["offered"] += 1
        q = tx.base.copy()
        low, spacing = solver.solve(b)
        key = hashlib.sha256(np.round(low, 7).tobytes()).digest()
        if key in cache:
            continue
        cache.add(key)
        q[tx.moving] = low
        d = (q - tx.base)[tx.moving]
        reads = np.array([v.score(d) for v in first])
        if reads[:, 0].min() < -margin:
            continue
        counts["smile"] += 1
        g, z = probes(probe(q, tx.ts))
        # Prefer changes that reduce the excess incisal separation on all
        # three joints. Check the opposing projection at a second pitch below.
        if (
            np.any(g >= g0)
            or np.any(z > 0.5)
            or any(t > 0.5 for t in probes(probe(q, tx.ts, 0.052))[1])
        ):
            continue
        counts["anatomy"] += 1
        more = np.array([v.score(d) for v in rest])
        if more[:, 0].min() < -margin:
            continue
        counts["other"] += 1
        scores = np.vstack([reads, more])
        evidence = float(scores[:, 1].mean())
        if evidence <= 0:
            continue
        cost = float(np.sum(g / g0) - 25.0 * evidence)
        keep.append(
            dict(
                control=asdict(b),
                cost=cost,
                score=evidence,
                support=spacing.tolist(),
                observed=scores.tolist(),
                edge=g.tolist(),
                location=z.tolist(),
            )
        )
    counts["distinct"] = len(cache)
    print("screen", counts, flush=True)
    return (
        dict(
            counts=counts,
            views=[v.k for v in first + rest],
            margin=margin,
            choices=sorted(keep, key=lambda x: x["cost"]),
        ),
        first + rest,
    )


def install(tag, tx, ref, q, record):
    out = ARCH / valid(tag)
    out.mkdir()
    m = ref.m
    state = m.s.model
    delta = q - tx.base
    if np.any(delta[~tx.moving]) or not np.any(delta):
        raise ValueError("Expected lower-only change")
    file = out / "bind.npz"
    np.savez_compressed(file, **dict(state, dental=state["dental"] + delta))
    write(
        out / "bind.json",
        dict(
            m.s.doc,
            parent=ref.base,
            parent_sha=m.seal["geometry"],
            file=digest(file),
            opponent=record,
        ),
    )


def run(tag, controls=False):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    tx = Transfer()
    ref = Reference("live4", "shift1")
    if tx.seal["shape"] != ref.m.seal["geometry"] or not np.array_equal(
        ref.m.m["moving"], tx.moving
    ):
        raise ValueError("Mismatched installed master")
    solver = Opponent(tx.low, tx.base[tx.moving], tx.high, tx.x)
    try:
        if controls:
            data, items = compare(tx, ref, solver)
            cards(out, tx.ts, items, {k: r["probes"] for k, r in data.items()})
            write(
                out / "controls.json",
                dict(
                    parent=tx.seal, results=data, seconds=round(monotonic() - start, 2)
                ),
            )
        else:
            report, screens = search(tx, ref, solver)
            file = out / "grid.json"
            write(file, report)
            failed = []
            for i, row in enumerate(report["choices"]):
                print("trial", i, row["control"], flush=True)
                q = tx.base.copy()
                q[tx.moving] = solver.solve(Bearing(**row["control"]))[0]
                result = test(tx, ref, q, screens)
                if not passed(result):
                    failed.append(dict(index=i, checks=result))
                    continue
                items = {"Before": tx.base, "Fitted": q}
                measurements = {k: probe(p, tx.ts) for k, p in items.items()}
                cards(out, tx.ts, items, measurements)
                record = dict(
                    source=tx.seal,
                    ledger=ref.inspector.seal,
                    grid=digest(file),
                    selected=i,
                    choice=row,
                    probes=measurements,
                    checks=result,
                    failed=failed,
                    seconds=round(monotonic() - start, 2),
                )
                write(out / "decision.json", record)
                install(
                    tag,
                    tx,
                    ref,
                    q,
                    dict(
                        study=tag,
                        index=i,
                        controls=row["control"],
                        decision=digest(out / "decision.json"),
                    ),
                )
                break
            else:
                write(out / "refused.json", dict(source=tx.seal, failures=failed))
                raise SystemExit("No feasible bearing")
        print(tag, round(monotonic() - start, 2))
    finally:
        ref.m.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--controls", action="store_true")
    run(**vars(cli.parse_args()))
