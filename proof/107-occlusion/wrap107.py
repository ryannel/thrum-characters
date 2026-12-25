"""Transport the oral lining, tongue and face with the articulated teeth."""

from time import monotonic
import argparse
import numpy as np
from scipy.spatial.distance import cdist
from data107 import valid, write, digest, OUT
from trace107 import load, bind, sample, numbers, frame


def locations(x, count):
    if x.shape[1:] != (3,) or not np.isfinite(x).all() or not 1 <= count <= len(x):
        raise ValueError("Check supports")
    j = np.argmax(x[:, 2])
    ids = []
    d = np.full(len(x), np.inf)
    for _ in range(count):
        ids.append(j)
        d = np.minimum(d, ((x - x[j]) ** 2).sum(1))
        j = np.argmax(d)
    if len(set(ids)) != count:
        raise ValueError("Repeated support")
    return np.array(ids)


def kernel(x, centers, width):
    w = cdist(x, centers, "sqeuclidean")
    w *= -0.5 / width**2
    return np.exp(w, out=w)


class Wrap:
    def __init__(self, m, width=11.0, damp=0.022, sites=144):
        if not 2.0 <= width <= 32.0 or not 1.0e-6 <= damp <= 2.0:
            raise ValueError("Check width or ridge")
        self.m = m
        self.sites = locations(m["rest"][m["teeth"]], sites)
        self.free = np.setdiff1d(np.arange(len(m["rest"])), m["teeth"])
        self.width = width
        self.damp = damp

    def solve(self, points, d):
        p = points[self.m["teeth"][self.sites]]
        K = kernel(p, p, self.width)
        K.flat[:: len(K) + 1] += self.damp
        return kernel(points[self.free], p, self.width) @ np.linalg.solve(
            K, d[self.sites]
        )

    def bind(self, i, delta, mix=1.0):
        x = frame(self.m, i, delta)
        base = self.m["rest"] + self.m["d"][i]
        j = self.m["teeth"]
        if mix:
            x[self.free] += mix * self.solve(base, (x - base)[j])
        if mix < 1.0:
            x[self.free] += (1.0 - mix) * self.solve(self.m["rest"], delta)
        return x


def run(
    tag,
    travel="travel2",
    study="bite3",
    group="lift14_settled",
    width=11.0,
    damp=0.022,
    sites=144,
    mix=1.0,
    sweep=False,
    quick=False,
    gate=False,
):
    if not 0 <= mix <= 1:
        raise ValueError("Check mix")
    out = OUT / valid(tag)
    out.mkdir()
    t0 = monotonic()
    motion, m = load(travel, "travel")
    d = bind(motion, m, study, group)
    wrap = Wrap(m, width, damp, sites)
    names = motion["names"]
    if quick:
        names = names[:22] + [
            n
            for n in names[22:]
            if n.startswith(("control/jaw", "partial/jaw", "control/tongue"))
        ]
    indices = [motion["states"][k]["index"] for k in names]
    summary = sample(m, names, lambda i: wrap.bind(indices[i], d, mix), sweep=sweep)
    counts = numbers(summary)
    seconds = round(monotonic() - t0, 2)
    print(tag, counts, seconds, flush=True)
    write(
        out / "wrap.json",
        dict(
            travel=travel,
            study=study,
            group=group,
            width=width,
            damp=damp,
            sites=sites,
            mix=mix,
            sweep=sweep,
            inputs=[
                digest(OUT / travel / "travel.json"),
                digest(OUT / study / "jaws.json"),
            ],
            quick=quick,
            results=counts,
            failures={k: v for k, v in summary.items() if v},
            seconds=seconds,
        ),
    )
    if gate and counts["failed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--travel", default="travel2")
    cli.add_argument("--study", default="bite3")
    cli.add_argument("--group", default="lift14_settled")
    cli.add_argument("--width", default=11.0, type=float)
    cli.add_argument("--damp", default=0.022, type=float)
    cli.add_argument("--sites", default=144, type=int)
    cli.add_argument("--mix", default=1.0, type=float)
    for key in ["sweep", "gate", "quick"]:
        cli.add_argument("--" + key, action="store_true")
    run(**vars(cli.parse_args()))
