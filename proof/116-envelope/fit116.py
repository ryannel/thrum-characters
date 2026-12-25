"""Fit visible outer tissue while preserving the photographed opening and wet boundary."""

import argparse
from time import monotonic
from copy import copy
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from cache100 import ROOT, valid, write, read, digest
from step108 import smooth, collect, profile_rows, STEP
from forms111 import Reference
from select108 import rendered, measure
from inspection.paired_evidence import refusal
from local108 import chart
from bind107 import Stage, OUT as ARCH
from harness.visible_mouth import Border
from inspection.visibility import dice
from mouth import GROUPS
from target import HOME
from inspection.contacts import Contacts

OUT = ROOT / ".cache/review116"


class Response:
    """All candidates are applied to the reopened parent before projection."""

    def __init__(self, src="live6", ledger="shift3"):
        self.ref = r = Reference(src, ledger)
        self.m = r.m
        self.base = r.base
        self.s = Stage(self.base, "travel6")
        self.chart = chart(self.s)
        self.n = len(self.s.model["active"])
        self.mask = self.s.model["active"] > 0
        self.skin = self.s.m["skin"]
        if not np.array_equal(self.skin, np.arange(len(self.skin))):
            raise ValueError("Check skin material order")
        self.rows = self.chart[self.skin, 0]
        self.H = smooth(self.s)
        self.stages = (self.s, Stage(self.base, "travel7"), self.m.s)
        self.trees = [Contacts(s.m["rest"], s.m["tri"]) for s in self.stages[:2]]
        self.trees.append(self.m.tree)
        self.seal = dict(
            geometry=self.m.seal, desk=r.inspector.seal, base=r.base, src=src
        )

    def close(self):
        for tree in self.trees[:2]:
            tree.close()
        self.m.close()

    def action(self, a):
        self.a = a
        self.p = self.ref.positions[a]
        self.ref.inspector.a = a
        self.parents = [
            s.position(s.names.index("target/" + a)) for s in self.stages[:2]
        ] + [self.p]
        if max(self.collide(np.zeros((self.n, 3)))):
            raise ValueError("Unclear baseline")

    def collide(self, d):
        from trace107 import forbidden, masks

        return [
            len(forbidden(tree.pairs(p + s.op @ d), masks(s.m)))
            for s, p, tree in zip(self.stages, self.parents, self.trees, strict=True)
        ]

    def test(self, d, check=True):
        p = self.p + self.m.op @ d
        report, merit = measure(
            self.m, self.a, p, self.ref.baseline[self.a], self.ref.slot
        )
        failed = refusal(report, tolerance=0.008, identity=0.008)
        desk = self.ref.inspector.reject(p, self.ref.slot) if check else None
        return dict(
            contact=self.collide(d),
            denied=failed,
            desk=desk,
            report=report,
            merit=merit,
            displacement=float(np.linalg.norm(d, axis=1).max()),
        )


def boundary(model, v, s, lab, p, d, kind, movable, action="stay", factor=1.0):
    """Follow a moving silhouette even when a new patch becomes visible."""
    group = lab > 0 if kind == "whole" else np.isin(lab, GROUPS[kind])
    if not group.any() or group.all():
        return []
    b = Border.sample(group, STEP)
    f = s.hit.ravel()
    skin = (f >= 0) & (s.part.ravel() == 1)
    i, j = b.inside, b.outside
    z = np.nan_to_num(s.depth.ravel(), nan=-1e4)
    point = np.where(z[i] >= z[j], i, j)
    # A boundary between the two skin labels is a material edge.
    # An optical boundary is supported by its nearer skin triangle.
    weight = np.full(len(point), factor)
    use = skin[point]
    if movable is not None:
        use &= movable[point]
    if not use.any():
        return []
    b = b.at(use)
    point = point[use]
    weight = weight[use]
    if action == "stay":
        eq = collect(
            model, v, s, p, point, b.axis, np.zeros(len(point)), weight, d, 1.0
        )
        return [] if eq is None else [eq]
    out = []
    for u, n, diff, w in b.pairs(action, max_distance=6.0):
        eq = collect(
            model, v, s, p, point[u], n, diff, w * weight[u] * np.sqrt(0.5), d, 1.0
        )
        if eq is not None:
            out.append(eq)
    return out


class Skin:
    def __init__(
        self,
        r,
        dry=3,
        lock=4.0,
        hold=0.012,
        target=0.25,
        profile=2.2,
        protect=True,
        omit=(),
    ):
        self.r = r
        self.hold = hold
        self.scale = profile
        self.omit = omit
        self.lock = lock
        self.target = target
        self.protect = protect
        allow = np.zeros(r.n, bool)
        allow[r.skin] = r.rows >= dry
        allow &= r.mask
        self.use = allow
        self.j = np.repeat(allow, 3)
        self.reg = r.H[self.j][:, self.j] * hold
        self.blocks = []
        self.ref = {}
        self.profile = []
        self.d = np.zeros((r.n, 3))
        self.info = []
        self.build()

    def build(self):
        """Constrain original visibility using one fixed registration for each camera."""
        r = self.r
        m = r.m
        p = r.p
        for k, v in m.views[r.a].items():
            if k in self.omit:
                continue
            s, lab = m.project(v, p)
            if v.sign:
                self.profile.append(k)
            # Even a disputed interior colour can be left unchanged without
            # training toward it. Record departures independently of source support.
            if v.sign and "opening" in v.exclude:
                continue
            for kind, factor in [
                ("opening", 1.0),
                ("whole", 0.38),
                ("enamel", 1.0),
                ("tongue", 1.0),
                ("lower_teeth", 0.8),
            ]:
                if kind == "whole" and v.sign:
                    continue
                if kind in v.exclude or not v.z[kind + "_core"].any():
                    continue
                if self.lock:
                    self.blocks += boundary(
                        m, v, s, lab, p, self.d, kind, None, "stay", self.lock * factor
                    )
                if self.target and kind in ("opening", "whole"):
                    self.ref[k, kind] = Border.sample(v.z[kind + "_likely"], STEP)
        if not self.profile:
            raise ValueError("No visible profile registered")

    def rows(self):
        r = self.r
        m = r.m
        p = r.p + m.op @ self.d
        equations = list(self.blocks)
        errors = {}
        for k, v in m.views[r.a].items():
            if k in self.omit:
                continue
            s, lab = m.project(v, p)
            if v.sign:
                idx, n, d, w = profile_rows(v, s)
                eq = collect(m, v, s, p, idx, n, d, w * self.scale, self.d, 1.65)
                if eq is not None:
                    equations.append(eq)
                x = v.trace(s.part > 0)
                errors[k] = float(np.mean(x * x) ** 0.5)
            for kind in ("opening", "whole"):
                if (k, kind) in self.ref:
                    equations += boundary(
                        m,
                        v,
                        s,
                        lab,
                        p,
                        self.d,
                        kind,
                        None,
                        self.ref[k, kind],
                        self.target,
                    )
        if not equations:
            raise ValueError("Missing rows")
        return equations, errors

    def solve(self):
        equations, scores = self.rows()
        A = sparse.vstack([e[0] for e in equations], format="csr")[:, self.j]
        b = np.concatenate([e[1] for e in equations])
        system = splu((self.reg + A.T @ A).tocsc())
        delta = system.solve(A.T @ b)
        target = np.zeros_like(self.d)
        target[self.use] = delta.reshape(-1, 3)
        self.update(target, scores)

    def update(self, target, scores):
        r = self.r
        shift = target - self.d
        k = 0
        while k < 9:
            trial = self.d + 0.65**k * shift
            if not max(r.collide(trial)):
                break
            k += 1
        else:
            trial = self.d
        self.d = trial
        self.info.append(
            dict(
                scores=scores,
                damping=k,
                peak=float(np.linalg.norm(trial, axis=1).max()),
            )
        )


def brief(action, row):
    errors = [
        round(v["profile"][1], 2) for v in row["report"].values() if "profile" in v
    ]
    checks = row["desk"]
    print(
        action,
        errors,
        round(row["displacement"], 2),
        row["contact"],
        "denied",
        str(row["denied"])[:195],
        "desk",
        str(checks)[:150],
        flush=True,
    )


def run(
    tag,
    actions=("aa", "smile", "bite"),
    src="live6",
    ledger="shift3",
    rounds=6,
    dry=3,
    lock=4.0,
    hold=0.012,
    target=0.25,
    profile=2.2,
    omit=(),
    factory=Skin,
):
    out = OUT / valid(tag)
    out.mkdir()
    tick = monotonic()
    r = Response(src, ledger)
    try:
        log = {}
        options = dict(
            dry=dry, lock=lock, hold=hold, target=target, profile=profile, omit=omit
        )
        for a in actions:
            r.action(a)
            step = factory(r, **options)
            points = []
            for j in range(rounds):
                step.solve()
                points.append(step.d.copy())
                print(a, j, step.info[-1], round(monotonic() - tick, 2), flush=True)
            test = r.test(step.d)
            brief(a, test)
            file = out / (valid(a) + ".npz")
            np.savez_compressed(file, d=points)
            log[a] = dict(file=digest(file), test=test, log=step.info)
        sec = round(monotonic() - tick, 2)
        write(
            out / "result.json",
            dict(
                options=options,
                rounds=rounds,
                seal=r.seal,
                actions=log,
                seconds=sec,
                method=factory.__name__,
            ),
        )
        print(tag, sec, flush=True)
    finally:
        r.close()


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--actions", nargs="+", default=("aa", "smile", "bite"))
    cli.add_argument("--rounds", type=int, default=6)
    cli.add_argument("--dry", type=float, default=3)
    cli.add_argument("--lock", type=float, default=4.0)
    cli.add_argument("--hold", type=float, default=0.012)
    cli.add_argument("--target", type=float, default=0.25)
    cli.add_argument("--profile", type=float, default=2.2)
    cli.add_argument("--omit", nargs="+", default=())
    return cli


if __name__ == "__main__":
    run(**vars(parser().parse_args()))
