"""Account for the exposed band on the profile as well as aperture continuity."""

import numpy as np
from fit116 import parser, run, boundary, STEP
from sight116 import Guarded
from harness.visible_mouth import Border
from harness.articulated_contact import witnesses
from harness.lid_motion import Planes
from trace107 import masks, forbidden


class Rim(Guarded):
    def __init__(self, r, *, band=2.0, all_views=False, contact=100.0, **kw):
        super().__init__(r, **kw)
        self.band = band
        self.all_views = all_views
        self.contact = contact
        self.planes = []
        self.edges = {}
        for k, v in r.m.views[r.a].items():
            if k in self.omit or not v.sign and not self.all_views:
                continue
            if "lip_band" not in v.exclude and v.z["lip_band_core"].any():
                self.edges[k] = Border.sample(v.z["lip_band_likely"], STEP)

    def rows(self):
        equations, scores = super().rows()
        r = self.r
        m = r.m
        p = r.p + m.op @ self.d
        for k, b in self.edges.items():
            v = m.views[r.a][k]
            s, lab = m.project(v, p)
            equations += boundary(
                m, v, s, lab, p, self.d, "lip_band", None, b, self.band
            )
        return equations + self.planes, scores

    def update(self, target, scores):
        r = self.r
        if self.contact:
            for s, p, tree in zip(r.stages, r.parents, r.trees, strict=True):
                current = p + s.op @ target
                pairs = forbidden(tree.pairs(current), masks(s.m))
                if not len(pairs):
                    continue
                q = witnesses(
                    p,
                    current,
                    np.ones(1),
                    s.m["tri"],
                    pairs,
                    s.op,
                    margin=0.04,
                    iterations=10,
                )
                A = Planes(r.n).matrix(q.operator, q.directions)
                b = q.floor + A @ target.ravel()
                self.planes.append(
                    (A * self.contact, np.minimum(0.0, b) * self.contact)
                )
        super().update(target, scores)
        self.info[-1].update(
            contact=self.contact,
            planes=sum(len(v) for _, v in self.planes),
            band=self.band,
            all_views=self.all_views,
        )


def main():
    cli = parser()
    cli.add_argument("--beam", type=float, default=1.0)
    cli.add_argument("--budget", type=float, default=8.0)
    cli.add_argument("--release", type=float, default=0.0)
    cli.add_argument("--band", type=float, default=2.0)
    cli.add_argument("--contact", type=float, default=100.0)
    cli.add_argument("--all-views", action="store_true")
    opts = vars(cli.parse_args())
    params = {
        k: opts.pop(k)
        for k in ("beam", "budget", "release", "band", "contact", "all_views")
    }

    class Solver(Rim):
        def __init__(self, r, **kw):
            super().__init__(r, **params, **kw)

    run(**opts, factory=Solver)


if __name__ == "__main__":
    main()
