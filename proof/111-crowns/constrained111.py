"""Preserve multi-expression visibility while optimizing a single rigid dental row."""

import argparse
from time import monotonic
import numpy as np
from search111 import Projection, pool, choose, package, Reference, save
from cache100 import valid, write, digest
from mouth import label_mesh, GROUPS
from inspection.projection import Screen
from inspection.linear_visibility import Budget
from depth_inputs import draw
from joints111 import OUT, STEP


class Guard(Projection):
    def __init__(self, ref, a, k):
        super().__init__(ref, k, a)
        m = ref.m
        v = m.views[a][k]
        c = self.frame
        t = m.t[self.slot_zero(ref)]
        h, bc, z = draw(self.p, t, c.lens, c.affine, c.shape)
        parts = np.where(h >= 0, m.m["part"][self.slot_zero(ref)][h], 0)
        s = Screen(h, bc, z, None, parts)
        lab = label_mesh(s, t, m.chart)
        cover = v.shell
        use = (cover["part"] > 0) & ((h < 0) | (cover["depth"] > z))
        lab[use] = cover["labels"][use]
        self.static = lab
        self.scene = ref.baseline[a][k]["labels"]
        if not np.array_equal(np.where(self.base != 0, 7, lab), self.scene):
            raise ValueError("Check backing surface")
        self.regions = {}
        self.name = a + "/" + k
        for name, codes in GROUPS.items():
            support = v.z[name + "_core"]
            if not support.any() or name in v.exclude:
                continue
            possible = v.z[name + "_possible"]
            prior = np.isin(self.scene, codes)
            B = Budget.from_masks(prior, support, possible)
            meta = ref.inspector.ledger["rows"][self.name + "/" + name + "/area_delta"]
            limit = meta["tolerance"] / STEP**2
            want = int(v.z[name + "_likely"].sum())
            actual = int(prior.sum())
            changes = int(7 in codes) - np.isin(self.static, codes).astype(np.int8)
            self.regions[name] = (B, changes, support, possible, limit, actual - want)

    @staticmethod
    def slot_zero(ref):
        return ref.slot == 0

    def edits(self, trials):
        raw = np.zeros((len(self.regions), len(trials), 2))
        d = np.zeros_like(self.p)
        for i, (_, _, _, _, delta) in enumerate(trials):
            d[self.j] = delta
            new = self.draw(self.p + d)
            use = (new != 0) ^ (self.base != 0)
            if not use.any():
                continue
            sign = np.where(new[use] != 0, 1, -1)
            for j, (_, change, core, possible, _, _) in enumerate(
                self.regions.values()
            ):
                delta = sign * change[use]
                raw[j, i, 0] = delta.sum()
                raw[j, i, 1] = np.sum(
                    np.where(delta > 0, core[use], possible[use]) * delta
                )
        return raw

    def constraints(self, trials, margin, area):
        rows = []
        upper = []
        changes = self.edits(trials)
        details = []
        for (name, (b, _, _, _, budget, excess)), diff in zip(
            self.regions.items(), changes, strict=True
        ):
            if not np.any(diff):
                continue
            delta, good = diff.T
            costs, bound = b.loss(delta, good, margin)
            rows.extend([*costs, delta, -delta])
            upper.extend(
                [
                    bound,
                    bound,
                    area * budget + abs(excess) - excess,
                    area * budget + abs(excess) + excess,
                ]
            )
            details.extend(
                [
                    self.name + "/" + name + "/" + q
                    for q in ["least", "most", "area+", "area-"]
                ]
            )
        return rows, upper, details


def run(tag, tolerance=0.004, margin=0.006, area=0.8, guard=0.0, omit=None):
    if not 0 <= margin <= 0.008 or not 0 <= area <= 1:
        raise ValueError("Check reserves")
    tick = monotonic()
    ref = Reference()
    m = ref.m
    out = OUT / valid(tag)
    out.mkdir()
    try:
        views = {k: Projection(ref, k) for k in m.views["smile"]}
        trials = pool(ref, views)
        C = []
        rhs = []
        names = []
        for a in m.views:
            for k in m.views[a]:
                if k == omit:
                    continue
                q = Guard(ref, a, k)
                rows, b, desc = q.constraints(trials, margin, area)
                C.extend(rows)
                rhs.extend(b)
                names.extend(desc)
                print(a, k, len(C), round(monotonic() - tick, 2), flush=True)
        M = np.stack(C)
        r = np.array(rhs)
        np.savez_compressed(out / "constraints.npz", M=M, r=r)
        idx, score = choose(trials, views, tolerance, omit, guard=guard, limits=(M, r))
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
        write(
            out / "trial.json",
            dict(
                source=m.seal,
                choices=idx.tolist(),
                constraints=digest(out / "constraints.npz"),
                names=names,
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
        save(
            tag,
            m,
            d,
            dict(
                base=ref.base,
                method="material",
                options=options,
                tolerance=tolerance,
                guard=guard,
                omit=omit,
                score=score,
                quality=quality,
                area=area,
                margin=margin,
                trial=digest(out / "trial.json"),
                rays=rays,
                ledger=ref.inspector.seal,
                checks=checks,
                preview_pass=accept,
                seconds=elapsed,
            ),
        )
        print(tag, accept, elapsed)
    finally:
        m.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--tolerance", type=float, default=0.004)
    cli.add_argument("--margin", type=float, default=0.006)
    cli.add_argument("--area", type=float, default=0.8)
    cli.add_argument("--omit", choices=("front", "left", "low", "right45", "right"))
    cli.add_argument("--guard", type=float, default=0.0)
    run(**vars(cli.parse_args()))
