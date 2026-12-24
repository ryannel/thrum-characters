"""Evaluate and fit one shared set of contact constraints across a performance."""

import numpy as np
from scipy import sparse
from time import monotonic
from harness.sliding_contact import Projection, Bounds, lining, separate
from lip_rings import BOOTH
from perform import change
from interior import components
from conform import islands
from installed import install
from articulation100 import blend


def gather(f, k):
    state = f.rec["actions"][k]["controls"] if k else {}
    p = change(f.keys, state) + f.origin
    v = p[: len(f.rest)]
    return v, p


class Guard:
    def __init__(self, f, keys):
        self.f = f
        self.history = []
        b = np.asarray(BOOTH)
        self.keys = keys
        a = [gather(f, k) for k in keys]
        self.v = np.stack([x[0] for x in a])
        self.p = np.stack([x[1] for x in a])
        self.poses = {k: f.rec["actions"][k]["controls"] for k in f.rec["actions"]}
        x, y, z = (self.v - f.seam).transpose(2, 0, 1)
        self.mobile = mobile = np.any(
            (abs(x) < 64.0) & (y < 34.0) & (y > -54.0) & (z > -79.0), axis=0
        )
        faces = f.t[f.r == 0]
        self.skin = faces[mobile[faces].any(1)]
        self.hard = f.t[f.r >= 4]
        self.ops = (sparse.eye(len(mobile), format="csr"), f.L)
        self.mass = np.full(len(mobile), 0.17)
        self.mass[b[:, 1:10]] = 1.0
        self.mass[b[:, 2:6]] = 2.5
        q, _, isl = islands()
        internal = np.unique(q[isl == 1])
        inner = np.isin(np.arange(len(mobile)), internal)
        joint = np.isin(np.arange(len(mobile)), b[:, :2])
        self.inside = (inner[self.skin].sum(1) > 1) | (joint[self.skin].sum(1) == 3)
        for i, p in enumerate(self.p):
            if components(p, f.t, f.r)[0]:
                raise ValueError("Check existing contacts in " + keys[i])
        self.bounds = [
            self.support(p).combination(np.eye(len(self.v))[i])
            for i, p in enumerate(self.p)
        ]
        self.poses["rest"] = {}
        self.poses3 = {}

    def support(self, p):
        return lining(
            p[: len(self.mobile)],
            self.skin,
            self.inside,
            self.mobile,
            self.ops,
            p,
            self.hard,
        )

    def live(self, pair, a, d):
        f = self.f
        x, y = pair
        k = x + "-" + y + "-" + str(a)
        if k not in self.poses3:
            self.poses3[k] = (
                change(f.keys, blend(self.poses[x], self.poses[y], a)) + f.origin
            )
        p = self.poses3[k]
        coeff = np.array(
            [(1 - a) * (x == name) + a * (y == name) for name in self.keys]
        )
        q = p.copy()
        q[: len(self.mobile)] += np.einsum("i,ijk->jk", coeff, d)
        return p, q, coeff

    def test(self, d, sub=4, *, cut=False, extra=()):
        f = self.f
        faults = {}

        def check(p, q, c, name):
            hits, pairs = components(q, f.t, f.r)
            if not hits:
                return
            faults[name] = hits
            if cut:
                contacts = pairs[(f.r[pairs] == 0).any(1)]
                if not len(contacts):
                    raise ValueError("Unrelated collisions")
                self.bounds.append(
                    separate(p, f.t, contacts, self.mobile).combination(c)
                )

        for i, k in enumerate(self.keys):
            p = self.p[i].copy()
            p[: len(self.mobile)] += d[i]
            check(self.p[i], p, np.eye(len(self.v))[i], k)
        for pair in [
            ("smile", "aa"),
            ("aa", "bite"),
            ("smile", "bite"),
            ("aa", "oo"),
            ("rest", "smile"),
            ("rest", "aa"),
            ("sad", "smile"),
            *extra,
        ]:
            for a in np.linspace(0, 1, sub + 1)[1:-1]:
                p, q, c = self.live(pair, a, d)
                check(p, q, c, "+".join(pair) + str(a))
        print("faults", faults, flush=True)
        return faults

    def prepare(self, d, samples):
        """Use the provisional displacement to cull distant transition planes."""
        for x, y, a in samples:
            p, z, c = self.live((x, y), a, d)
            item = self.support(p).combination(c).restrict(d[:, self.mobile], 0.42)
            self.bounds.append(item)

    def solve(self, goal, iters=360, initial=None, **opts):
        tic = monotonic()
        sys = Projection(
            self.v, self.skin, self.mobile, Bounds.stack(self.bounds), self.mass, **opts
        )
        x, stats = sys.solve(goal, iterations=iters, initial=initial)
        stats["seconds"] = round(monotonic() - tic, 3)
        self.history.append(stats)
        print(stats, flush=True)
        return x

    def store(self, d, label, stats, start, kind="travel", **kw):
        f = self.f
        rows = {}
        for i, k in enumerate(self.keys):
            v = self.v[i]
            xyz = self.p[i].copy()
            xyz[: len(v)] += d[i]
            rows[k] = (d[i], xyz - f.origin, dict(stats, solver=self.history))
        install(f.src.name, label, kind, start, rows, **kw)
