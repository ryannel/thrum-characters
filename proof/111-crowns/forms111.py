"""Probe controlled local changes to the facing surfaces of one shared row."""

from time import monotonic
import argparse
import numpy as np
from cache100 import valid, write, read, digest
from joints111 import IDS, PAIRS, TARGETS, frame
from local108 import Model
from select108 import identities, rendered, measure, ARCH
from poses109 import load, HOME
from separate109 import pose
from full108 import Inspector
from inspection.paired_evidence import refusal
from harness.proximal_shape import qualities, safe, facing_strip


class Basis:
    def __init__(self, m, **options):
        self.slot = identities(m)
        self.m = m
        self.j = m.m["teeth"]
        self.p = p = m.geometry("rest")[0]
        self.all = m.t[self.slot != 0]
        self.ts = {i: m.t[self.slot == i] for i in IDS}
        self.frames = {pair: frame(p, self.ts, pair) for pair in PAIRS}
        self.strips = {}
        for pair in TARGETS:
            a, b = pair
            self.strips[pair] = facing_strip(
                self.frames[pair],
                p,
                np.unique(self.ts[a]),
                np.unique(self.ts[b]),
                **options
            )
        self.options = options

    def change(self, weights):
        if weights.shape != (len(TARGETS), 12):
            raise ValueError("Check joint controls")
        d = np.zeros_like(self.p)
        for pair, row in zip(TARGETS, weights, strict=True):
            z = self.strips[pair]
            d[z.vertices] += z.apply(row)
        return d

    def diagnose(self, d):
        q = self.p + d
        clearance = {}
        for pair, f in self.frames.items():
            a, b = pair
            n = f.axes[:, 2]
            gap = (q[self.ts[b]] @ n).min() - (q[self.ts[a]] @ n).max()
            clearance[str(pair)] = float(gap)
        qualities_ = qualities(self.p, q, self.all)
        return dict(
            ok=safe(qualities_) and min(clearance.values()) > 0.03,
            face=qualities_,
            clearance=clearance,
            peak=float(np.linalg.norm(d, axis=1).max()),
        )


class Reference:
    def __init__(self, src="live3", ledger="chosen3", fraction=1.0):
        data, poses = load(src)
        m = self.m = Model(data["src"], data["travel"])
        doc = read(HOME / data["master"] / "master.json")
        if (
            data["sha"] != doc["sha256"]
            or m.seal["geometry"] != data["shape"]
            or m.seal["motion"] != data["motion"]
        ):
            raise ValueError("Changed rig")
        self.base = data["src"]
        self.slot = identities(m)
        self.positions = {a: pose(m, poses[a], 0, "live") for a in m.views}
        self.inspector = Inspector(m, doc, ledger, fraction)
        self.baseline = {}
        for a, p in self.positions.items():
            self.baseline[a] = {
                k: rendered(m, p, v, self.slot) for k, v in m.views[a].items()
            }
            self.inspector.start(a, p, self.baseline[a])

    def inspect(self, d, actions=None):
        rows = {}
        for a in actions or self.positions:
            p = self.positions[a] + d
            crossed = len(self.m.hits(p))
            numbers, merit = measure(self.m, a, p, self.baseline[a], self.slot)
            failures = refusal(numbers, tolerance=0.008, identity=0.008)
            self.inspector.a = a
            desk = self.inspector.reject(p, self.slot)
            print(
                a,
                round(merit, 4),
                crossed,
                "paired",
                failures,
                "desk",
                desk,
                flush=True,
            )
            rows[a] = dict(
                measures=numbers, merit=merit, contact=crossed, deny=failures, desk=desk
            )
        return rows


def save(tag, model, d, record):
    out = ARCH / valid(tag)
    out.mkdir()
    s = model.s
    j = model.m["teeth"]
    delta = d[j]
    if np.any(delta[model.m["moving"]]) or (
        np.count_nonzero(delta) != np.count_nonzero(d)
    ):
        raise ValueError("Changed a part outside the upper row")
    file = out / "bind.npz"
    np.savez_compressed(file, **dict(s.model, dental=s.model["dental"] + delta))
    write(
        out / "bind.json",
        dict(
            s.doc,
            parent=record["base"],
            parent_sha=model.seal["geometry"],
            file=digest(file),
            proximal=record,
        ),
    )


def run(tag, scale=0.55, support="all", **opts):
    tick = monotonic()
    ref = Reference()
    m = ref.m
    try:
        basis = Basis(m, **opts)
        weights = np.full((len(TARGETS), 12), scale)
        if support == "mid":
            weights[[i for i, pair in enumerate(TARGETS) if pair != (-1, 1)]] = 0.0
        d = basis.change(weights)
        diag = basis.diagnose(d)
        print("form", diag, flush=True)
        checks = ref.inspect(d)
        elapsed = round(monotonic() - tick, 2)
        save(
            tag,
            m,
            d,
            dict(
                base=ref.base,
                method="uniform",
                support=support,
                weights=weights.tolist(),
                parameters=opts,
                quality=diag,
                ledger=ref.inspector.seal,
                checks=checks,
                seconds=elapsed,
            ),
        )
        print(tag, elapsed)
    finally:
        m.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--support", choices=("all", "mid"), default="all")
    cli.add_argument("--scale", type=float, default=0.55)
    cli.add_argument("--reach", type=float, default=1.65)
    cli.add_argument("--vertical", type=float, default=0.32)
    cli.add_argument("--spread", type=float, default=0.32)
    cli.add_argument("--width", type=float, default=0.24)
    run(**vars(cli.parse_args()))
