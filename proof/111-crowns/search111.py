"""Choose evidence-supported local crown responses without a compensating camera shift."""

from time import monotonic
import argparse
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from forms111 import Reference, Basis, save
from joints111 import TARGETS, STEP, OUT
from cache100 import valid, write
from evidence107 import evidence
from raster import raster
from harness.proximal_shape import qualities, safe


class Projection:
    """Hold the entire visible scene behind one arch constant during search."""

    def __init__(self, ref, k, action="smile"):
        m = ref.m
        v = m.views[action][k]
        p = ref.positions[action]
        self.p = p
        self.j = m.m["teeth"]
        index = np.full(len(p), -1)
        index[self.j] = np.arange(len(self.j))
        sel = ref.slot != 0
        self.frame = c = v.frame
        self.t = index[m.t[sel]]
        if self.t.min() < 0:
            raise ValueError("Check upper arch mask")
        self.ids = ref.slot[sel].astype(np.int8)
        static = raster(c.project(p), m.t[~sel], *c.shape)[2]
        shell = v.shell
        z = shell["depth"]
        self.depth = np.maximum(
            static, np.where(shell["part"] > 0, z / (1 - c.lens.inverse * z), -1.0e4)
        )
        self.obs = evidence(m.f.images[k])
        self.base = self.draw(p)
        if not np.array_equal(self.base, ref.baseline[action][k]["teeth"]):
            raise ValueError(
                (
                    "Occlusion mismatch",
                    k,
                    int(np.sum(self.base != ref.baseline[action][k]["teeth"])),
                )
            )
        self.n = int(self.obs.positive.sum())
        self.ex = int(self.obs.excluded.sum())
        self.count = np.bincount(self.obs.labels.ravel() + 7, minlength=15)
        self.count[7] = 0

    def draw(self, p):
        g, b, z = raster(self.frame.project(p[self.j]), self.t, *self.frame.shape)
        return np.where((g >= 0) & (z > self.depth), self.ids[g], 0)

    def evaluate(self, d):
        test = self.draw(self.p + d)
        use = test != self.base
        u, w = self.base[use], test[use]
        pos, neg = self.obs.positive[use], self.obs.excluded[use]
        address = self.obs.labels[use]
        plus = np.bincount(address[(w == address) & (address != 0)] + 7, minlength=15)
        minus = np.bincount(address[(u == address) & (address != 0)] + 7, minlength=15)
        delta = (w != 0).astype(int) - (u != 0)
        hits = int(delta @ pos)
        intrusion = int(delta @ neg)
        identities = plus - minus
        read = np.r_[hits, -intrusion, identities].astype(float)
        return read

    def limits(self):
        count = self.count.copy()
        count[count * STEP**2 < 4.0] = 0
        return np.r_[self.n, self.ex, count]


def options():
    # Fixed families span a short incisal fill, the full facing band
    # and a higher shoulder. Candidate indices are shared by all pairs.
    for design in (
        {},
        dict(reach=2.1, vertical=0.27, spread=0.40, width=0.31),
        dict(reach=1.65, vertical=0.56, spread=0.31, width=0.30),
    ):
        for side in ((1.0, 1.0), (1.0, 0.0), (0.0, 1.0)):
            for u in (0.15, 0.30, 0.45, 0.55, 0.68):
                yield design, u * np.repeat(side, 6)


def pool(ref, views):
    group = {}
    for design, w in options():
        key = tuple(design.items())
        if key not in group:
            group[key] = Basis(ref.m, **design)
    trials = []
    for j, pair in enumerate(TARGETS):
        start = len(trials)
        for settings, w in options():
            b = group[tuple(settings.items())]
            strip = b.strips[pair]
            d = np.zeros_like(b.p)
            d[strip.vertices] = strip.apply(w)
            if not safe(qualities(b.p, b.p + d, np.vstack([b.ts[i] for i in pair]))):
                continue
            ray = {k: v.evaluate(d) for k, v in views.items()}
            trials.append((j, settings, w, ray, d[b.j]))
        print(pair, len(trials) - start, flush=True)
    return trials


def choose(
    trials, views, tolerance=0.004, omit=None, skip=None, guard=0.0, limits=None
):
    chosen = [k for k in views if k != omit]
    if len(chosen) < 2 or not 0 <= tolerance <= 0.008 or not 0 <= guard <= 1:
        raise ValueError("Check locks")
    n = len(trials)
    gain = np.zeros(n)
    support = np.zeros(n, int)
    C = []
    bound = []
    for k in chosen:
        values = np.array([t[3][k] for t in trials]).T
        size = views[k].limits()
        reliable = size > 0
        C.extend(-values[reliable])
        bound.extend(np.floor(size[reliable] * tolerance))
        # Directly score agreement on first-hit enamel, its signed
        # address, and definite negative pixels in each perspective.
        per = values.sum(0)
        support += per > 0
        C.append(-per)
        bound.append(0.0)
        gain += per / max(1, size[0])
    joints = np.array([t[0] for t in trials])
    C.extend(np.eye(len(TARGETS))[joints].T)
    bound.extend(np.ones(len(TARGETS)))
    if limits is not None:
        matrix, rhs = limits
        C.extend(matrix)
        bound.extend(rhs)
    if skip:
        for i in skip:
            C.append(np.isin(np.arange(n), i).astype(float))
            bound.append(len(i) - 1)
    cost = np.array([np.sum(t[-1] ** 2) for t in trials])
    score = gain - guard * cost * 0.001
    usable = (support >= 2) & (score > 1e-8)
    sol = milp(
        -score * 1.0e5,
        integrality=np.ones(n),
        constraints=LinearConstraint(np.vstack(C), -np.inf, bound),
        bounds=Bounds(0.0, usable.astype(float)),
        options=dict(mip_rel_gap=0.0),
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    idx = np.flatnonzero(sol.x > 0.5)
    return idx, float(score[idx].sum())


def package(ref, views, trials, idx):
    base = Basis(ref.m)
    d = np.zeros_like(base.p)
    rows = []
    for i in idx:
        j, s, w, r, delta = trials[i]
        rows.append(dict(pair=TARGETS[j], index=int(i), options=s, weights=w.tolist()))
        d[base.j] += delta
    quality = base.diagnose(d)
    states = {}
    for k, v in views.items():
        total = v.evaluate(d)
        additive = (
            np.sum([trials[i][3][k] for i in idx], 0)
            if len(idx)
            else np.zeros_like(total)
        )
        own = v.limits()
        good = own > 0
        states[k] = dict(
            added=int(total[0]),
            excess=int(-total[1]),
            number=int(total[2:].sum()),
            difference=float(abs(total - additive).max()),
            worst=float(np.max(-total[good] / own[good])),
            score=int(total.sum()),
        )
    return d, rows, quality, states


def run(tag, tolerance=0.004, omit=None, guard=0.0):
    tick = monotonic()
    ref = Reference()
    m = ref.m
    try:
        views = {k: Projection(ref, k) for k in m.views["smile"]}
        trials = pool(ref, views)
        idx, score = choose(trials, views, tolerance, omit, guard=guard)
        d, options, quality, rays = package(ref, views, trials, idx)
        print("selection", idx, quality["face"], flush=True)
        for k, r in rays.items():
            print(k, r, flush=True)
        checks = ref.inspect(d)
        accept = (
            quality["ok"]
            and all(r["score"] >= 0 for r in rays.values())
            and all(
                not (r["deny"] or r["contact"] or r["desk"]) for r in checks.values()
            )
        )
        elapsed = round(monotonic() - tick, 2)
        save(
            tag,
            m,
            d,
            dict(
                base=ref.base,
                method="discrete",
                options=options,
                tolerance=tolerance,
                guard=guard,
                omit=omit,
                score=score,
                quality=quality,
                rays=rays,
                ledger=ref.inspector.seal,
                checks=checks,
                preview_pass=accept,
                seconds=elapsed,
            ),
        )
        out = OUT / valid(tag)
        out.mkdir()
        write(
            out / "trials.json",
            dict(
                source=m.seal,
                choices=idx.tolist(),
                limits={k: v.limits().tolist() for k, v in views.items()},
                trials=[
                    dict(
                        joint=j,
                        options=s,
                        weights=w.tolist(),
                        rays={k: v.tolist() for k, v in ray.items()},
                        cost=float(np.sum(delta**2)),
                    )
                    for j, s, w, ray, delta in trials
                ],
            ),
        )
        print(tag, accept, elapsed)
    finally:
        m.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--tolerance", type=float, default=0.004)
    cli.add_argument("--omit", choices=("front", "left", "low", "right45", "right"))
    cli.add_argument("--guard", type=float, default=0.0)
    run(**vars(cli.parse_args()))
