"""Test consistency of the lip contour, oral lining and a moving jaw.

Development procedure. Reopen complete editable copies for all measurements.
A clean contact check is necessary but does not judge likeness.
"""

import argparse
from time import monotonic
import numpy as np
from scipy import sparse
from harness.sliding_contact import DrivenBounds, Projection
from oral_contact import Guard, gather
from interior import components
from lip_outline import extended, flank_planes
from opening import SAMPLES, observe, aperture_planes
from perform_views import Face
from installed import prepare
from harness.labial_shell import Band, soft
from lip_rings import BOOTH
from conform import islands
from copy import deepcopy
from articulation100 import blend
from perform import change


def cases():
    main = [("smile", "smile", 0.0)]
    for k in ("aa", "bite", "rest", "sad", "oo", "ee", "labial"):
        main += [(k, "smile", a) for a in (0.25, 0.5, 0.75)]
    return main


def drive(f, g, jaw):
    """Precondition the skin on a different articulated jaw path.

    Use separating axes from the known clear path. Recompute newly crossed
    pairs until the driven endpoint and the sampled transitions clear.
    """
    before = deepcopy(g.poses)
    g.poses["smile"]["jawOpen"] = jaw

    # pairs marked against previous known clear endpoints
    def at(m, a, b, u):
        return change(f.keys, blend(m[a], m[b], u)) + f.origin

    samples = []
    for a, b, u in cases():
        w = (1 - u) * (a == "smile") + u * (b == "smile")
        samples.append((a, b, u, w, at(before, a, b, u), at(g.poses, a, b, u)))
    v = samples[0][-1][: len(f.rest)]
    cuts = []
    log = []
    d = np.zeros_like(v)
    for it in range(10):
        bad = 0
        for a, b, u, w, p, q in samples:
            x = q.copy()
            x[: len(v)] += w * d
            hits, pairs = components(x, f.t, f.r)
            if not hits:
                continue
            if components(p, f.t, f.r)[0]:
                raise ValueError("Check prior motion")
            bad += sum(hits.values())
            pairs = pairs[(f.r[pairs] == 0).any(1)]
            if not len(pairs):
                raise ValueError(hits)
            cuts.append(DrivenBounds.from_motion(p, q, f.t, pairs, g.mobile, amount=w))
            print("crossings", a, b, u, hits)
        if not bad:
            return d, log
        sys = Projection(
            v[None],
            g.skin,
            g.mobile,
            DrivenBounds.stack(cuts),
            g.mass,
            smooth=6,
            limit=0.72,
            penalty=(12.0, 12.0),
        )
        step, stats = sys.solve(np.zeros_like(v[None]), iterations=170, initial=d[None])
        d = step[0]
        print(it, bad, stats)
        log.append(dict(stats, crossings=bad))
    raise ValueError("No clear seed")


class Driven(Guard):
    def __init__(self, f, keys, jaw):
        super().__init__(f, keys)
        self.rebase = np.zeros_like(self.v)
        if keys[0] != "smile":
            raise ValueError("Expected smile first")
        self.rebase[0], self.driving = drive(f, self, jaw)
        self.orig = gather(f, "smile")[1]
        m = len(f.rest)
        self.p[0] = self.orig
        self.p[0, :m] += self.rebase[0]
        self.v[0] = self.p[0, :m]
        self.bounds[0] = self.support(self.p[0]).combination(np.eye(len(self.v))[0])

    def live(self, pair, a, d):
        p, q, c = super().live(pair, a, d + self.rebase)
        r = p.copy()
        r[: len(self.mobile)] += np.einsum("i,ijk->jk", c, self.rebase)
        return r, q, c

    def store(self, d, *a, **kw):
        data, xyz = self.p[0].copy(), self.v[0].copy()
        try:
            self.p[0] = self.orig
            self.v[0] = self.orig[: len(self.mobile)]
            return super().store(d + self.rebase, *a, **kw)
        finally:
            self.p[0] = data
            self.v[0] = xyz


def trial(
    master,
    label,
    *,
    weight=4.5,
    floor=0.67,
    aim=0.94,
    ap=0.2,
    limit=0.57,
    n=4,
    jaw=0.085,
    kshape=5.0,
    bend=5.0,
    elastic=5.0,
    cap=1.42,
    lower=None,
    flank=0.0,
    edge=0.0,
    source="headoral2",
    records="angles"
):
    if not (0.0 <= jaw <= 0.55 and 1 <= n <= 16 and 0 <= ap <= 1.0):
        raise ValueError("Check jaw, cycles or aperture")
    if (
        (lower is not None and not 0.0 <= lower <= 1.0)
        or not (0.0 <= flank <= 50.0 and 0.0 <= edge <= 50.0)
        or (ap == 0.0 and (flank or edge))
    ):
        raise ValueError("Check opening, silhouette or jaw drive")
    tick = monotonic()
    prepare(master, label, "bulk")
    f = Face(master, records)
    q, _, isl = islands()
    b = np.array(BOOTH)
    band = Band(b, q, isl == 1, f.L, f.rest)
    opts = dict(weight=weight, floor=floor, aim=aim)
    receipt = dict(
        opts,
        jaw=jaw,
        ap=ap,
        limit=limit,
        n=n,
        kshape=kshape,
        bend=bend,
        elastic=elastic,
        cap=cap,
        locations=len(band.idx),
        lower=lower,
        flank=flank,
        edge=edge,
    )
    receipt["initial_jaw"] = f.rec["actions"]["smile"]["controls"]["jawOpen"]
    if ap > 0:
        receipt["measurements"], _, cones = observe(source, records)
        if flank or edge:
            for views in cones:
                for c in views:
                    extended(c, source)
    active = dict(smile=jaw)
    if lower is not None:
        f.rec["actions"]["aa"]["controls"]["jawOpen"] = lower
        active["aa"] = lower
    g = Driven(f, ["smile", "aa"], jaw)
    receipt["driving"] = g.driving
    goal = np.zeros_like(g.v)
    g.prepare(goal, SAMPLES + [("oo", "smile", 0.5)])
    d = goal.copy()
    last = None
    for i in range(n):
        matrices = []
        for j, k in enumerate(g.keys):
            extra = [band.constrain(g.v[j], g.mobile, d[j], **opts)]
            extra.append(
                soft(
                    band,
                    f.rest,
                    g.v[j],
                    g.mobile,
                    d[j],
                    kshape=kshape,
                    bend=bend,
                    elastic=elastic,
                    cap=cap,
                )
            )
            if ap > 0:
                rows, rhs = aperture_planes(
                    f,
                    j,
                    g,
                    d,
                    cones[j],
                    b,
                    np.unique(q[isl == 1]),
                    gain=ap,
                    refine=True,
                )
                extra.append((rows, rhs))
                if flank or edge:
                    extra.append(flank_planes(f, j, g, d, cones[j], b, flank, edge))
            matrices.append(
                (
                    sparse.vstack([row for row, _ in extra]),
                    np.concatenate([r for _, r in extra]),
                )
            )
        A = sparse.block_diag([m for m, _ in matrices], format="csr"), np.concatenate(
            [y for _, y in matrices]
        )
        d = g.solve(goal, 380, d, extra=A, limit=limit, penalty=(30.0, 18.0))
        for j in range(len(d)):
            print(
                "lip",
                g.keys[j],
                *[
                    np.round(r["thickness"][1], 2)
                    for r in band.stats(g.v[j] + d[j]).values()
                ]
            )
        if not g.test(
            d,
            cut=True,
            extra=[
                ("oo", "smile"),
                ("ee", "smile"),
                ("labial", "smile"),
                ("sad", "aa"),
                ("labial", "aa"),
                ("ee", "aa"),
            ],
        ):
            last = d.copy()
            receipt["selected_cycle"] = i + 1
    if last is None:
        raise ValueError("No clean trial")
    receipt["thickness"] = {
        k: band.stats(v + change)
        for k, v, change in zip(g.keys, g.v, last, strict=True)
    }
    g.store(last, label, receipt, tick, kind="bulk", jaw=active)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master")
    parser.add_argument("label")
    parser.add_argument(
        "--jaw",
        type=float,
        default=0.085,
        help="Development drive for the whole case, fraction of jawOpen",
    )
    parser.add_argument(
        "--ap",
        type=float,
        default=0.20,
        help="Strength of the view-based aperture term",
    )
    parser.add_argument("--n", type=int, default=4, help="Solver cycles")
    parser.add_argument("--source", default="headoral2")
    parser.add_argument("--records", default="angles")
    parser.add_argument("--lower", type=float, help="AA jaw opening")
    parser.add_argument(
        "--flank", type=float, default=0.0, help="Profile outline weight"
    )
    parser.add_argument("--edge", type=float, default=0.0, help="Dry lip border weight")
    for key, value in dict(kshape=5.0, bend=5.0, elastic=5.0, limit=0.57).items():
        parser.add_argument("--" + key, type=float, default=value)
    trial(**vars(parser.parse_args()))
