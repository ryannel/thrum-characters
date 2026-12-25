"""Fit under incremental tissue distortion bounds evaluated at three levels."""

import argparse
import numpy as np
from scipy import sparse
from liner116 import Rim, parser, run
from harness.tissue_motion import Tangents


class Elastic(Rim):
    def __init__(self, r, *, bound=0.42, material=0.12, stiffness=40.0, **kw):
        super().__init__(r, **kw)
        self.bound = bound
        self.material = material
        self.stiffness = stiffness
        self.tangent = []
        self.passes = 6
        for s, p in zip(r.stages, r.parents):
            t = s.m["tri"][s.m["part"] == 1]
            changed = (abs(s.op) @ self.use.astype(float)) > 1.0e-7
            t = t[changed[t].any(1)]
            a = Tangents(p, t, s.op)
            self.tangent.append(a)
            if s.level == 0:
                K = a.energy(minimum=1.0)
                self.reg += (
                    sparse.kron(K[self.use][:, self.use], sparse.eye(3), format="csr")
                    * material
                )

    def barriers(self, trial):
        result = []
        for a in self.tangent:
            rows = a.support(trial, 0.92 * self.bound, maximum=160)
            if rows is not None:
                mat, b = rows
                result.append((mat * self.stiffness, b * self.stiffness))
        return result

    def update(self, target, scores):
        speeds = [float(a.change(target).max()) for a in self.tangent]
        factor = min(1.0, self.bound / max(1.0e-9, max(speeds)))
        super().update(factor * target, scores)
        self.info[-1].update(
            bound=self.bound,
            stiffness=self.stiffness,
            material=self.material,
            scale=factor,
            rate=speeds,
            achieved=[float(a.change(self.d).max()) for a in self.tangent],
        )


def main():
    cli = parser()
    extra = dict(
        beam=0.75,
        budget=6.0,
        release=0.0,
        band=1.5,
        contact=100.0,
        bound=0.42,
        material=0.12,
        stiffness=40.0,
    )
    for k, v in extra.items():
        cli.add_argument("--" + k, type=float, default=v)
    cli.add_argument("--all-views", action="store_true")
    opts = vars(cli.parse_args())
    params = {k: opts.pop(k) for k in (*extra, "all_views")}

    class Solver(Elastic):
        def __init__(self, r, **kw):
            super().__init__(r, **params, **kw)

    run(**opts, factory=Solver)


if __name__ == "__main__":
    main()
