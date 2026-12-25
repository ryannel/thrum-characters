"""Follow the moving mandible rigidly. Label every collision by actual surfaces."""

from time import monotonic
from collections import Counter
import argparse
import numpy as np
from data107 import valid, write, read, digest, OUT
from inspection.contacts import Contacts


def load(tag, key):
    path = OUT / valid(tag)
    doc = read(path / (key + ".json"))
    f = path / (key + ".npz")
    if doc["file"] != digest(f):
        raise ValueError("Check geometry receipt")
    with np.load(f) as z:
        data = dict(z)
    return doc, data


def bind(motion, m, study, group):
    doc, data = load(study, "jaws")
    if doc["inputs"] != motion["inputs"] or motion["host"] != doc["host"]:
        raise ValueError("Check motion source")
    x = m["rest"][m["teeth"]]
    if not np.allclose(
        data["lift14_untouched"][m["moving"]], x[m["moving"]], rtol=0.0, atol=0.00005
    ):
        raise ValueError("Check articulation")
    q = data[group]
    return q - x


def masks(m):
    # 1 skin, 5 upper, 6 lower, 7 tongue, 8 gum, 9 mandibular gum.
    t = m["tri"]
    part = m["part"].copy()
    moving = np.zeros(len(m["rest"]), bool)
    moving[m["teeth"]] = m["moving"]
    part[(part == 8) & moving[t[:, 0]]] = 9
    return part


def forbidden(pairs, tags):
    a, b = tags[pairs].T
    own = ((np.minimum(a, b) == 5) & (np.maximum(a, b) == 8)) | (
        (np.minimum(a, b) == 6) & (np.maximum(a, b) == 9)
    )
    return pairs[~own]


def tally(ids, tags):
    x = tags[ids]
    names = np.array(
        [
            "none",
            "skin",
            "eye",
            "iris",
            "pupil",
            "upper",
            "lower",
            "tongue",
            "upper gum",
            "lower gum",
        ]
    )
    types, counts = np.unique(np.sort(x, axis=1), axis=0, return_counts=True)
    return {"/".join(names[t]): int(n) for t, n in zip(types, counts, strict=True)}


def frame(m, i, delta):
    x = m["rest"] + m["d"][i]
    d = delta.copy()
    d[m["moving"]] = d[m["moving"]] @ m["R"][i]
    x[m["teeth"]] += d
    return x


def sample(m, names, positions, *, teeth_only=False, sweep=False):
    live = masks(m)
    sel = np.isin(live, [5, 6, 8, 9]) if teeth_only else live > 0
    tri = m["tri"][sel]
    tags = live[sel]
    summary = {}
    prev = None
    with Contacts(m["rest"], tri) as tree:
        for i, k in enumerate(names):
            p = positions(i)

            def hits(q=None):
                a = forbidden(tree.pairs(p, q), tags)
                return tally(a, tags) if len(a) else {}

            summary[k] = hits()
            if sweep and k.startswith("take/"):
                if prev is not None:
                    summary["sweep/" + k[5:]] = hits(prev)
                prev = p
    return summary


def numbers(summary):
    counts = Counter()
    for row in summary.values():
        counts.update(row.keys())
    return dict(
        n=len(summary),
        failed=sum(bool(v) for v in summary.values()),
        cases=dict(counts),
        peak=max(sum(row.values()) for row in summary.values()),
    )


def run(
    tag,
    travel="travel2",
    study="bite3",
    groups=("lift14_settled",),
    teeth_only=False,
    sweep=False,
    gate=False,
):
    out = OUT / valid(tag)
    out.mkdir()
    t0 = monotonic()
    motion, m = load(travel, "travel")
    data = {}
    for name in ("rest", *groups):
        delta = (
            np.zeros((len(m["teeth"]), 3))
            if name == "rest"
            else bind(motion, m, study, name)
        )
        summary = sample(
            m,
            motion["names"],
            lambda i: frame(m, i, delta),
            teeth_only=teeth_only,
            sweep=sweep,
        )
        counts = numbers(summary)
        print(name, counts, round(monotonic() - t0, 2), flush=True)
        data[name] = dict(
            counts=counts, failures={k: v for k, v in summary.items() if v}
        )
    write(
        out / "trace.json",
        dict(
            travel=travel,
            study=study,
            teeth_only=teeth_only,
            sweep=sweep,
            inputs=[
                digest(OUT / travel / "travel.json"),
                digest(OUT / study / "jaws.json"),
            ],
            results=data,
            seconds=round(monotonic() - t0, 2),
        ),
    )
    if gate and any(row["counts"]["failed"] for row in data.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--travel", default="travel2")
    cli.add_argument("--study", default="bite3")
    cli.add_argument("--groups", nargs="+", default=["lift14_settled"])
    for key in ["sweep", "teeth-only", "gate"]:
        cli.add_argument("--" + key, action="store_true")
    run(**vars(cli.parse_args()))
