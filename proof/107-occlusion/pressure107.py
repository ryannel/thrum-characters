"""Keep a shared closed-lip response through an arch change."""

from time import monotonic
import argparse
import numpy as np
from scipy import sparse
from data107 import valid, write, read, digest, OUT
from bind107 import Stage
from clear107 import metric
from trace107 import masks, forbidden
from harness.articulated_contact import Cuts, witnesses, restrict
from harness.lip_roll import Release
from inspection.tissue_gap import margins, sections, channel, closest, point, stencil
from inspection.contacts import Contacts
from lip_rings import BOOTH
from conform import islands


def margin_faces(s):
    raw = sparse.load_npz(OUT / s.tag / "operator.npz")
    q, _, isl = islands()
    if raw.shape[1] != q.max() + 1:
        raise ValueError("Check skin operator")
    vals = np.zeros((raw.shape[1], 2))
    vals[:, 0] = 12.0
    vals[np.unique(q[isl == 1]), 0] = -1.0
    for patch in BOOTH:
        vals[patch, 0] = np.arange(len(patch))[:, None]
        vals[patch, 1] = np.arange(patch.shape[1]) - 12.0
    return margins(s.m["tri"][s.m["part"] == 1], raw @ vals)


def scans(first, count):
    if first.level or not 11 <= count <= 121:
        raise ValueError("Need cage and section count")
    ids = np.asarray(BOOTH)[:, 2, 12]
    ix = first.model["indices"]
    j = np.searchsorted(ix, ids)
    if not np.array_equal(ix[j], ids):
        raise ValueError("Check corners")
    out = {}
    for k in ["rest", "target/sad", "target/seal"]:
        i = first.names.index(k)
        a, b = sorted(first.position(i)[j, 0])
        out[i] = (a + b) / 2 + np.linspace(-0.42, 0.42, count) * (b - a)
    return out


def pressure(s, i, faces, stations, p, u, overlap, gap):
    pitches = np.arange(-90.0, 91.0, 1.0)
    z = np.deg2rad(pitches)
    R = np.stack([np.cos(z), -np.sin(z)], axis=1)
    A, n, d = [], [], []
    measurements = []
    for x in stations:
        a, b = [sections(p, t, x) for t in faces]
        if a is None or b is None:
            raise ValueError("Incomplete section")
        dist, ia, ib = closest(a, b)
        if dist < 0.00001:
            raise ValueError("Section intersected")
        diff = point(a, ia) - point(b, ib)
        delta = stencil(a, ia) - stencil(b, ib)
        # Keep a nonzero opening between actual surfaces. Tighten wide
        # sections on the smooth levels while protecting cage clearance.
        A.append(delta)
        n.append(np.r_[0.0, diff / dist])
        d.append(min(0.045, dist * 0.8) - dist)
        if s.level and gap:
            A.append(delta)
            n.append(np.r_[0.0, -diff / dist])
            d.append(dist - gap)
        width = channel(a, b, pitches)
        k = width.argmax()
        measurements.append([dist, width[k], pitches[k]])
        if s.level and width[k] > -overlap - 0.08:
            a0 = (a.sites @ R[k]).argmin()
            b0 = (b.sites @ R[k]).argmax()
            A.append(a.bary[a0] - b.bary[b0])
            n.append(np.r_[0.0, -R[k]])
            d.append(width[k] + overlap)
    c = Cuts(
        sparse.vstack(A, format="csr") @ s.op,
        np.stack(n),
        np.ones((len(n), 1)),
        np.array(d),
    )
    c.floor += c.evaluate(u)
    return c, np.array(measurements)


class Guard:
    """Preserve the aperture on other controls while solving closure.

    The response has just one spatial field, scaled by the measured closed
    component. Gather all constraints about the same clean input and keep
    them for successive iterations.
    """

    def __init__(self, s, weights):
        self.s = s
        m = s.m
        t = m["tri"]
        # The smooth levels have fewer passages at risk than the cage.
        # Watch the oral skin for self-intersection. Re-test on the complete rig.
        edge = m["anchor"]
        refs = np.max(abs(m["rest"] - edge) / [39.0, 26.0, 42.0], axis=1) < 1.0
        self.tri = t[(m["part"] == 1) & refs[t].any(1)]
        self.tree = Contacts(m["rest"], self.tri)
        self.samples = [
            (i, u, s.position(i)) for i, u in enumerate(weights) if u > 0.002
        ]
        self.watch = set()

    def close(self):
        self.tree.close()

    def cuts(self, d, check_all, margin):
        out = []
        q = self.s.op @ d[0]
        for j, (i, u, base) in enumerate(self.samples):
            if not check_all and j not in self.watch:
                continue
            p = base + u * q
            bad = self.tree.pairs(p)
            if not len(bad):
                continue
            self.watch.add(j)
            z = witnesses(
                base,
                p,
                np.array([u]),
                self.tri,
                bad,
                self.s.op,
                margin=margin,
                iterations=10,
            )
            z.floor += z.evaluate(d)
            out.append(z)
        return out


def resolve(stages, plan, K, steps, overlap, gap, slack, weights=None):
    curves = [margin_faces(s) for s in stages]
    u = np.zeros((1, K.shape[0], 3))
    history = []
    extra = []
    base = {(s.level, i): s.position(i) for s in stages for i in plan}
    trees = {}
    guard = Guard(stages[0], weights) if weights is not None else None
    try:
        for s in stages:
            trees[s.level] = Contacts(s.m["rest"], s.m["tri"])
        for j in range(steps + 1):
            measures = {}
            rows = []
            for s, faces in zip(stages, curves, strict=True):
                for i, x in plan.items():
                    ref = base[s.level, i]
                    terms, log = pressure(
                        s, i, faces, x, ref + s.op @ u[0], u, overlap, gap
                    )
                    rows.append(terms)
                    measures[f"{s.level}/{s.names[i]}"] = np.quantile(
                        log, [0.0, 0.5, 1.0], axis=0
                    ).tolist()
            history.append(dict(measures=measures))
            print(
                j,
                "rest",
                np.array(measures["2/rest"])[:, :2].round(3).tolist(),
                flush=True,
            )
            if j == steps:
                break
            attempts = []
            for repeat in range(32):
                patch, log = restrict(
                    Cuts.stack(rows + extra), np.eye(1), K, slack=slack, maxiter=180
                )
                pending = []
                for s in stages:
                    tri = s.m["tri"]
                    part = masks(s.m)
                    for i in plan:
                        ref = base[s.level, i]
                        now = ref + s.op @ patch[0]
                        hits = forbidden(trees[s.level].pairs(now), part)
                        if len(hits):
                            cut = witnesses(
                                ref, now, np.ones(1), tri, hits, s.op, margin=0.04
                            )
                            cut.floor += cut.evaluate(patch)
                            pending.append(cut)
                if guard is not None:
                    pending.extend(guard.cuts(patch, repeat == 0 or not pending, 0.022))
                attempts.append(
                    dict(solve=log, hits=sum(len(q.floor) for q in pending))
                )
                if not pending:
                    break
                extra.extend(pending)
            else:
                raise ValueError("Could not clear closed states")
            u = patch
            history[-1].update(attempts=attempts)
            print(
                "changed",
                len(attempts),
                round(log["peak"], 3),
                round(log["shortfall"][-1], 4),
                flush=True,
            )
    finally:
        if guard is not None:
            guard.close()
        for h in trees.values():
            h.close()
    return u, history


def run(
    tag,
    src="soft9",
    targets=("travel6", "travel7", "travel8"),
    count=45,
    steps=4,
    overlap=0.05,
    gap=0.50,
    slack=0.0005,
    guards=False,
):
    out = OUT / valid(tag)
    out.mkdir()
    t0 = monotonic()
    stages = [Stage(src, n) for n in targets]
    first = stages[0]
    if [q.level for q in stages] != [0, 1, 2]:
        raise ValueError("Check levels")
    from target import HOME

    roll = read(HOME / valid(first.rec["host"]) / "master.json")["wet_roll"]
    file = OUT.parent / "review102" / valid(roll["fit"]) / "fit.json"
    if digest(file) != roll["receipt"]:
        raise ValueError("Check release")
    rel = Release(**read(file)["release"])
    W = np.array([rel.weights(first.rec["states"][n]["controls"]) for n in first.names])
    plan = scans(first, count)
    if not np.all(W[list(plan), 0] == 1.0):
        raise ValueError("Check closure weights")
    K, _ = metric(first, 7.0, 2.0)
    u, log = resolve(
        stages, plan, K, steps, overlap, gap, slack, W[:, 0] if guards else None
    )
    data = first.model
    F = np.column_stack([first.F, W])
    D = np.concatenate([data["shape"], u, np.zeros_like(u)])
    channels = first.doc["report"]["channels"] + [[k] for k in roll["keys"]]
    np.savez_compressed(out / "bind.npz", **dict(data, shape=D, coeff=F))
    write(
        out / "bind.json",
        dict(
            first.doc,
            parent=src,
            parent_sha=digest(OUT / src / "bind.json"),
            report=dict(first.doc["report"], channels=channels),
            pressure=dict(
                roll=roll["receipt"],
                cases=log,
                targets=targets,
                guards=guards,
                count=count,
                steps=steps,
                overlap=overlap,
                gap=gap,
                slack=slack,
                seconds=round(monotonic() - t0, 2),
            ),
            file=digest(out / "bind.npz"),
        ),
    )
    print(tag, round(monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--src", default="soft9")
    cli.add_argument("--targets", nargs="+", default=["travel6", "travel7", "travel8"])
    for k, v in dict(count=45, steps=4, overlap=0.05, gap=0.5, slack=0.0005).items():
        cli.add_argument("--" + k, type=type(v), default=v)
    cli.add_argument("--guards", action="store_true")
    run(**vars(cli.parse_args()))
