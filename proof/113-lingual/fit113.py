"""Fit one tongue surface against all supported cameras and the installed rig."""

from time import monotonic
import argparse
import numpy as np
import cv2
from scipy.stats import qmc
from trace113 import Source, Replay, STEP, OUT, KEYS, valid, write, digest, card
from harness.lingual_shape import TonguePose
from harness.lingual_volume import volume
from harness.proximal_shape import qualities, safe
from inspection.lingual_profile import edge
from inspection.linear_visibility import Budget
from inspection.visibility import dice
from forms111 import ARCH
from raster import raster


def extent(mask):
    col = mask.sum(0)
    row = mask.sum(1)

    def span(q):
        h = np.cumsum(q)
        f = np.array([0.02, 0.98]) * (h[-1] - 1)
        ids = np.floor(f)
        a = np.searchsorted(h, ids, side="right")
        b = np.searchsorted(h, ids + 1, side="right")
        return float(np.diff(a + (b - a) * (f - ids))[0] + 1.0)

    return np.array([span(col), span(row)])


class Camera:
    """Hold all other layers fixed, including teeth behind the old tongue."""

    def __init__(self, x, k):
        self.v = v = x.views[k]
        m = x.m
        self.k = k
        self.c = c = v.frame
        self.o = x.o
        self.tr = x.tr
        projected = c.project(x.p)
        t = m.t[m.part != 7]
        z = v.shell["depth"]
        h, b, d = raster(projected, t, *c.shape)
        fixed = np.where(v.shell["part"] > 0, z / (1 - c.lens.inverse * z), -1.0e4)
        self.depth = np.maximum(d, fixed)
        self.enamel = (d > fixed) & (h >= 0) & np.isin(m.part[m.part != 7][h], (5, 6))
        self.base, foot = self.layers(x.v)
        visible = self.enamel & ~self.base
        if not np.array_equal(
            visible, np.isin(x.ref.baseline["aa"][k]["labels"], (3, 7))
        ):
            raise ValueError("Check isolated row")
        self.anchor = visible
        self.tooth = int(v.z["enamel_likely"].sum())
        self.tolerance = abs(int(visible.sum()) - self.tooth) + 4.0 / STEP**2
        self.uncertain = not np.any(v.z["tongue_core"])
        if self.uncertain:
            self.possible = v.z["tongue_possible"]
            self.earlier = int(self.base.sum())
            self.excess = int(np.count_nonzero(self.base & ~self.possible))
            return
        ledger = x.ref.inspector.ledger["rows"]["aa/" + k + "/tongue/blocked"]
        radius = ledger["details"]["margin"] / STEP
        rows = np.arange(-int(radius), int(radius) + 1)
        self.kernel = ((rows[:, None] ** 2 + rows**2) <= radius**2).astype("B")
        self.maximum = ledger["error"] + ledger["tolerance"]
        if not np.array_equal(self.base, x.ref.baseline["aa"][k]["labels"] == 6):
            raise ValueError("Check isolated visibility")
        self.core, self.likely, self.possible = [
            v.z["tongue_" + s] for s in ("core", "likely", "possible")
        ]
        if not self.core.any() or "tongue" in v.exclude:
            raise ValueError("Insufficient supported tongue")
        self.s = float(dice(self.likely, self.base))
        self.earlier = int(self.base.sum())
        self.aim = int(self.likely.sum())
        self.budget = Budget.from_masks(self.base, self.core, self.possible)
        self.wanted = extent(self.likely)
        self.allow = abs(extent(self.base) - self.wanted) + 0.8 / STEP
        self.allow_area = abs(self.earlier - self.aim) + 4.0 / STEP**2
        # The low view can see the upper outline of the tongue. The upper
        # edge in the front view can be cut off by the teeth.
        self.profile = x.edge if k == "low" else None

    def layers(self, v):
        h, b, z = raster(self.c.project(v + self.o), self.tr, *self.c.shape)
        return (h >= 0) & (z > self.depth), h >= 0

    def draw(self, v):
        return self.layers(v)[0]

    def evaluate(self, v):
        a, foot = self.layers(v)
        n = int(np.count_nonzero(a))
        if self.uncertain:
            outside = int(np.count_nonzero(a & ~self.possible))
            return dict(
                size=n,
                outside=outside,
                growth=max(0, n - self.earlier, outside - self.excess),
            )
        if n < 30:
            raise ValueError("Missing tongue")
        gain = 2.0 * int(np.count_nonzero(self.likely & a)) / (self.aim + n) - self.s
        g = int(np.count_nonzero(a & ~self.base & self.core)) - int(
            np.count_nonzero(self.base & ~a & self.possible)
        )
        b = self.budget
        j = n - self.earlier
        floor = (2.0 * g - (b.most if j > 0 else b.least) * j) / (n + b.minimum)
        error = np.maximum(0.0, abs(extent(a) - self.wanted) - self.allow)
        excess = max(0.0, abs(n - self.aim) - self.allow_area)
        blocked = self.core & foot & (cv2.dilate(a.astype("B"), self.kernel) == 0)
        enamel = int(np.count_nonzero(self.enamel & ~a))
        area = int(np.count_nonzero(blocked)) * STEP**2
        row = dict(
            covered=area,
            tooth_area=enamel,
            hidden_error=max(0.0, area - self.maximum),
            enamel_error=max(0.0, abs(enamel - self.tooth) - self.tolerance),
            dice=gain + self.s,
            gain=gain,
            area=n,
            lower=min(0.0, floor),
            area_excess=excess,
            span_excess=float(error.max()),
        )
        if self.profile:
            y = np.where(a.any(0), a.argmax(0), np.nan)
            row.update(self.profile.read(y))
        return row


class Search:
    def __init__(self, x, include=("front", "low", "right45"), guard=True):
        self.x = x
        prior = Replay(x)
        rest = x.s.position(x.s.names.index("rest"))[x.z] - x.o
        raw = prior.stages(midline=0.0)["vocal"] + prior.live - x.v
        self.source = prior.seal
        self.basis = TonguePose(x.r, rest, x.v, x.tr, raw)
        self.cameras = {k: Camera(x, k) for k in include}
        self.guard = {
            k: Camera(x, k)
            for k, v in x.views.items()
            if guard and not v.z["tongue_core"].any()
        }
        self.band = x.edge.dip()
        self.before = {k: c.evaluate(x.v) for k, c in self.cameras.items()}
        self.count = 0
        self.fail = 0
        self.keep = []

    def offer(self, w):
        self.count += 1
        try:
            v = self.basis.fit(w)
            geom = qualities(self.x.v, v, self.x.tr)
            if not safe(geom):
                raise ValueError("strain")
            rows = {k: c.evaluate(v) for k, c in self.cameras.items()}
        except ValueError:
            self.fail += 1
            return 1.0e3
        # Keep a lexicographic distinction between estimated deterioration
        # and observations with insufficient support for a decision.
        improvement = np.mean([r["gain"] for r in rows.values()])
        penalty = 0.0
        feasible = True
        for r in rows.values():
            penalty += (
                12.0 * max(0.0, -0.006 - r["lower"])
                + 0.00024 * r["area_excess"]
                + 0.00036 * r["enamel_error"]
                + 0.009 * r["hidden_error"]
                + 0.016 * r["span_excess"]
                + 6.0 * max(0.0, -r["gain"])
            )
            if (
                r["lower"] < -0.008
                or r["area_excess"] > 0.003
                or r["enamel_error"] > 0.003
                or r["hidden_error"] > 0.00009
                or r["span_excess"] > 0.003
                or r["gain"] < -0.00001
            ):
                feasible = False
        guards = {k: c.evaluate(v) for k, c in self.guard.items()}
        for metrics in guards.values():
            if metrics["growth"]:
                penalty += 0.00018 * metrics["growth"]
                feasible = False
        objective = -improvement + 0.00028 * np.sum(w * w)
        if "low" in rows:
            r = rows["low"]
            lo, aim, hi = self.band
            outside = max(0.0, lo - r["drop"], r["drop"] - hi)
            penalty += 0.007 * outside
            objective += (
                0.0028 * r["unsupported"]
                + 0.001 * r["abs_error"]
                + 0.0007 * abs(r["drop"] - aim)
            )
            if outside > 0.0 or r["unsupported"] >= self.before["low"]["unsupported"]:
                feasible = False
        score = float(objective + penalty)
        if feasible:
            self.keep.append(
                dict(
                    score=float(objective),
                    weights=w.tolist(),
                    views=rows,
                    guards=guards,
                    mesh=geom,
                )
            )
        return score

    def explore(self, count, seed=113):
        limits = self.basis.limits
        tick = monotonic()
        rng = np.random.default_rng(seed)
        # Exact ablations supply starting points without hand-setting a
        # character's geometry. The population then explores coupled motion.
        m = len(limits)
        zero = np.zeros(m)
        samples = []
        for t in np.linspace(0, 1, 25):
            for k in (0, -0.4, 0.4):
                w = zero.copy()
                w[0] = t
                w[2] = k
                samples.append(w)

        def grade(pool):
            for w in pool:
                yield (self.offer(w), w)

        initial = qmc.Sobol(m, scramble=True, seed=seed).random_base2(8)
        sigma = (limits[:, 1] - limits[:, 0]) * 0.25
        first = (initial - 0.5) * sigma * 1.6
        first[:, 0] = initial[:, 0]
        ranked = list(grade(samples)) + list(grade(first))
        for i in range(count):
            ranked = sorted(ranked, key=lambda a: a[0])[:28]
            best = ranked[0]
            print(
                i,
                round(best[0], 6),
                self.count,
                self.fail,
                len(self.keep),
                round(monotonic() - tick, 2),
                flush=True,
            )
            decay = max(0.018, 0.58 * 0.80**i)
            pool = np.stack([r[1] for r in ranked])
            parents = pool[rng.integers(len(pool), size=108)]
            step = rng.normal(size=parents.shape) * decay * sigma
            step[::3] *= 0.32
            step[1::3] *= rng.random(step[1::3].shape) < 0.3
            mutated = parents + step
            a, b, c = pool[rng.integers(len(pool), size=(3, 60))]
            mixed = a + 0.67 * (b - c)
            ranked.extend(grade(np.clip(np.vstack([mutated, mixed]), *limits.T)))
        seen = set()
        for row in sorted(self.keep, key=lambda q: q["score"]):
            key = tuple(np.round(row["weights"], 4))
            if key not in seen:
                yield row
                seen.add(key)


def evaluate(x, search, row):
    v = search.basis.fit(row["weights"])
    d = np.zeros_like(x.p)
    d[x.z] = v - x.v
    obs = x.inspect(v)
    for k, c in search.cameras.items():
        labels = x.m.project(x.views[k], x.p + d)[1]
        if not np.array_equal(labels == 6, c.draw(v)):
            raise ValueError("Check isolated layer")
    report = x.ref.inspect(d, ["aa"])["aa"]
    return dict(observed=obs, inspection=report), v


def run(tag, count=12, seed=113, limit=15, no_guard=False, omit=None):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    x = Source()
    try:
        include = tuple(k for k in ("front", "low", "right45") if k != omit)
        search = Search(x, include, guard=not no_guard)
        rows = list(search.explore(count, seed))
        write(
            out / "candidates.json",
            dict(
                parent=x.seal,
                source=search.source,
                seed=seed,
                omitted=omit,
                guard=not no_guard,
                iterations=count,
                dimensions=search.basis.names,
                total=search.count,
                invalid=search.fail,
                accepted=len(rows),
                before=search.before,
                pool=rows,
            ),
        )
        print("preliminary", len(rows), flush=True)
        checks = []
        for i, row in enumerate(rows[: 1 if omit else limit]):
            item, v = evaluate(x, search, row)
            checks.append(item)
            q = item["inspection"]
            if omit:
                card(
                    out / "omission.jpg",
                    x,
                    {"Reference": None, "Earlier": x.v, "Omit " + omit: v},
                    {"Earlier": x.inspect(x.v), "Omit " + omit: item["observed"]},
                )
                write(
                    out / "omission.json",
                    dict(
                        parent=x.seal,
                        pool=digest(out / "candidates.json"),
                        index=0,
                        omitted=omit,
                        trial=item,
                        seconds=round(monotonic() - tick, 2),
                    ),
                )
                print(tag, omit, round(monotonic() - tick, 2), flush=True)
                return
            if not (q["contact"] or q["deny"] or q["desk"]):
                print("trial", i, np.round(row["weights"], 2), row["views"], flush=True)
                card(
                    out / "selection.jpg",
                    x,
                    {"Reference": None, "Earlier": x.v, "Proposal": v},
                    {"Earlier": x.inspect(x.v), "Proposal": item["observed"]},
                )
                write(
                    out / "result.json",
                    dict(
                        parent=x.seal,
                        pool=digest(out / "candidates.json"),
                        index=i,
                        checks=checks,
                        seconds=round(monotonic() - tick, 2),
                    ),
                )
                break
        else:
            write(out / "refused.json", dict(checks=checks))
            raise SystemExit("No coupled solution")
        print(tag, round(monotonic() - tick, 2))
    finally:
        x.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--count", type=int, default=12)
    cli.add_argument("--seed", type=int, default=113)
    cli.add_argument("--limit", type=int, default=15)
    cli.add_argument("--no-guard", action="store_true")
    cli.add_argument("--omit", choices=("front", "low", "right45"))
    run(**vars(cli.parse_args()))
