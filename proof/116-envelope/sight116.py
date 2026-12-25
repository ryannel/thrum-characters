"""Preserve multiple projected regions while updating the physical profile."""

import numpy as np
from scipy import sparse
from fit116 import Skin, parser, run, STEP, collect, GROUPS, boundary
from harness.screen_guard import Aperture, solve_fields
from harness.screen_moments import Boundary
from harness.lid_motion import Planes
from inspection.visibility import coordinates


class Guarded(Skin):
    def __init__(self, r, *, beam=3.0, budget=7.0, release=0.12, **opts):
        self.beam = beam
        self.budget = budget
        self.release = release
        super().__init__(r, **opts)
        m = r.m
        self.initial = {}
        self.original = {}
        self.fore = {}
        self.keep = {}
        self.probes = {}
        for k, v in m.views[r.a].items():
            if k in self.omit:
                continue
            s, lab = m.project(v, r.p)
            # Later corrections can bring previously hidden tissue into view.
            if v.sign and "opening" in v.exclude:
                continue
            if self.beam and not v.sign:
                rim = np.isin(lab, GROUPS["opening"])
                guard = Aperture.from_mask(rim, STEP)
                j = m.m["skin"]
                j = j[(m.chart[j, 0] >= 2.0) & (m.chart[j, 0] <= 11.0)]
                origin = v.frame.project(r.p[j])[:, :2]
                offset, dist, _ = guard.coordinates(origin)
                # The dry surface behind the opening can be on the far
                # cheek. Use only material on its near side in this view.
                q = v.frame.lens.project(r.p[j])[:, 2]
                pix = np.rint(origin).astype(int)
                inside = (
                    ((pix >= 0) & (pix < np.array(v.frame.shape))).all(1)
                    & (dist < 10)
                    & (offset >= -0.08)
                )
                u = pix[inside]
                near = s.depth[u[:, 1], u[:, 0]]
                limit = (~np.isfinite(near)) | (q[inside] >= near - 5.0)
                j = j[inside][limit]
                origin = origin[inside][limit]
                self.probes[k] = (guard, j, origin)

    def constrain(self, v, p, trial):
        m = self.r.m
        guard, j, xy = self.probes[v.name]
        point = p[j]
        current = v.frame.project(point)[:, :2]
        use, n, err = guard.crossing(xy, current, 0.065, 1.8)
        J = v.frame.differential(point[use]) * STEP
        axis = np.einsum("ni,nij->nj", n, J)
        mat = Planes(self.r.n).matrix(m.op[j[use]], axis)
        if not len(n):
            return
        goal = mat @ trial.ravel() + err
        # The original pose must remain feasible. Use the actual nonlinear
        # test again once the normal and visible region have changed.
        goal = np.minimum(goal, 0.0)
        active = mat @ trial.ravel() < goal + 1e-7
        if np.any(active):
            return mat[active] * self.beam, goal[active] * self.beam

    def totals(self, k, v, s, lab, p, d):
        m = self.r.m
        z = np.nan_to_num(s.depth.ravel(), nan=-1e4)
        skin = (s.hit.ravel() >= 0) & (s.part.ravel() == 1)
        out = []
        for kind, codes in GROUPS.items():
            ref = v.z[kind + "_likely"]
            core = v.z[kind + "_core"]
            if (
                not core.any()
                or kind in v.exclude
                or ("enamel" in v.exclude and kind.endswith("teeth"))
            ):
                continue
            mask = np.isin(lab, codes)
            if np.count_nonzero(mask) * STEP**2 < 1:
                continue
            b = Boundary.grid(mask, STEP, allow_crop=True)
            i, j = b.inside, b.outside
            index = np.where(z[i] >= z[j], i, j)
            use = skin[index]
            if not use.any():
                continue
            item = collect(
                m,
                v,
                s,
                p,
                index[use],
                b.outward[use],
                np.zeros(use.sum()),
                np.ones(use.sum()),
                d,
                1.0,
            )
            if item is None:
                continue
            resolved = item[0]
            vals, J = b.variation(mask)
            fixed = self.initial.setdefault((k, kind), vals)
            target = self.fore.setdefault(
                (k, kind), np.r_[ref.sum() * STEP**2, *coordinates(ref, STEP)]
            )
            aim = fixed + np.clip(
                (target - fixed) * self.release,
                [-17.0, -0.6, -0.6, -1.2, -1.2],
                [17.0, 0.6, 0.6, 1.2, 1.2],
            )
            A = sparse.csr_matrix(J[:, use] / np.sqrt(STEP)) @ resolved
            w = self.budget / np.array([4.0, 0.55, 0.55, 0.8, 0.8])
            distance = aim - vals
            rhs = A @ d.ravel() + distance
            out.append((A.multiply(w[:, None]).tocsr(), w * rhs))
        return out

    def barriers(self, trial):
        return []

    def solve(self):
        r = self.r
        m = r.m
        d = self.d
        equations, scores = self.rows()
        p = r.p + m.op @ d
        coupled = []
        for k, v in m.views[r.a].items():
            if k in self.omit:
                continue
            s, lab = m.project(v, p)
            if self.budget:
                coupled += self.totals(k, v, s, lab, p, d)
            if self.lock and not (v.sign and "opening" in v.exclude):
                # Newly appearing material has its own moving boundary.
                for kind in ("opening", "lower_teeth", "tongue"):
                    ref = np.isin(r.ref.baseline[r.a][k]["labels"], GROUPS[kind])
                    if (
                        not ref.any()
                        or not v.z[kind + "_core"].any()
                        or kind in v.exclude
                    ):
                        continue
                    from harness.visible_mouth import Border

                    if (k, kind) not in self.keep:
                        self.keep[k, kind] = Border.sample(ref, STEP)
                    equations += boundary(
                        m,
                        v,
                        s,
                        lab,
                        p,
                        d,
                        kind,
                        None,
                        self.keep[k, kind],
                        0.82 * self.lock,
                    )

        def select(rows):
            return [(A[:, self.j], b) for A, b in rows]

        local = select(equations)
        moments = select(coupled)
        extra = []
        for i in range(getattr(self, "passes", 4)):
            q = solve_fields(self.reg, local + extra, moments)
            trial = np.zeros_like(d)
            trial[self.use] = q.reshape(-1, 3)
            pred = r.p + m.op @ trial
            additions = self.barriers(trial)
            for k in self.probes:
                item = self.constrain(m.views[r.a][k], pred, trial)
                if item is not None:
                    additions.append(item)
            if not additions:
                break
            extra += select(additions)
        self.update(trial, scores)
        self.info[-1].update(
            cuts=sum(len(q) for _, q in extra),
            beam=self.beam,
            budget=self.budget,
            release=self.release,
        )


if __name__ == "__main__":
    from functools import partial

    cli = parser()
    cli.add_argument("--beam", type=float, default=3.0)
    cli.add_argument("--budget", type=float, default=7.0)
    cli.add_argument("--release", type=float, default=0.12)
    opts = vars(cli.parse_args())
    params = {k: opts.pop(k) for k in ("beam", "budget", "release")}

    class Solver(Guarded):
        def __init__(self, r, **kw):
            super().__init__(r, **params, **kw)

    run(**opts, factory=Solver)
