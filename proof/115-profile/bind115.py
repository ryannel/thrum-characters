"""Hold the cameras fixed and intervene on each stage of the arch installation."""

import argparse
from time import monotonic
import numpy as np
from trace107 import load, OUT as ARCH
from local108 import Model, STEP
from inspection.visibility import dice
from mouth import GROUPS
from drive115 import OUT, valid, write, read, digest, BANDS, leaders


def stages(last):
    tags = []
    k = last
    while k:
        if k in tags:
            raise ValueError("Cycle in parent receipts")
        d = read(ARCH / valid(k) / "bind.json")
        tags.append(k)
        k = d.get("parent")
        if k and d["parent_sha"] != digest(ARCH / valid(k) / "bind.json"):
            raise ValueError("Edited parent")
    return tags[::-1]


def pose(m, action, row, model, bank):
    s = m.s
    state = "rest" if action == "rest" else "target/" + action
    idx = bank["names"].index(state)
    i = s.names.index(state)
    if (
        row["inputs"][0] != digest(ARCH / valid(row["travel"]) / "travel.json")
        or bank["master"] != s.rec["master"]
        or bank["states"][state] != s.rec["states"][state]
    ):
        raise ValueError("Check rig controls and host")
    if not np.array_equal(model["indices"], s.model["indices"]):
        raise ValueError("Different cage")
    w = model["coeff"][idx]
    delta = w @ model["shape"].reshape(len(w), -1)
    p = s.m["rest"] + s.m["d"][i] + s.op @ delta.reshape(-1, 3)
    teeth = s.m["teeth"]
    moving = s.m["moving"]
    p[teeth[~moving]] += model["dental"][~moving]
    p[teeth[moving]] += model["dental"][moving] @ s.m["R"][i]
    return p


def fronts(m, a, p):
    results = {}
    for k, v in m.views[a].items():
        s, lab = m.project(v, p)
        stats = {
            kind: float(dice(v.z[kind + "_likely"], np.isin(lab, codes)))
            for kind, codes in GROUPS.items()
        }
        if v.sign:
            x, who = leaders(dict(part=s.part, labels=lab), v.sign)
            y = (np.arange(len(x)) - 0.5 * (len(x) - 1)) * STEP + 7.5
            z = (x - v.edge) * STEP
            stats["bands"] = {}
            for key, (lo, hi) in BANDS.items():
                use = (y >= lo) & (y < hi) & np.isfinite(z)
                if use.sum() < 0.95 * (hi - lo) / STEP:
                    raise ValueError("Missing rows")
                stats["bands"][key] = dict(
                    rms=float((z[use] @ z[use] / use.sum()) ** 0.5),
                    bias=float(z[use].mean()),
                    materials=np.bincount(who[use], minlength=8).tolist(),
                )
        results[k] = stats
    return dict(contacts=len(m.hits(p)), views=results)


def run(tag, last="soften2", actions=("aa", "smile", "bite"), level=2):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    m = Model(last, "travel" + str(6 + level))
    results = {}
    chain = stages(last)
    meta = {}
    try:
        # Keep the new row in place while reverting the tissue, then swap
        # only soft, fixed or moving surfaces. These are diagnostic interventions.
        parts = m.m
        cloth = parts["skin"]
        tooth = parts["teeth"]
        rows = [parts["tongue"], tooth[~parts["moving"]], tooth[parts["moving"]], cloth]

        def record(n, make):
            scores = {}
            for a in actions:
                p = make(a)
                scores[a] = fronts(m, a, p)
            results[n] = scores
            print(
                n,
                np.round(
                    [
                        [
                            test["views"]["left"]["bands"][b]["rms"]
                            for b in ("middle", "lower")
                        ]
                        for test in scores.values()
                    ],
                    2,
                ).ravel(),
                [v["contacts"] for v in scores.values()],
                round(monotonic() - start, 1),
                flush=True,
            )

        for mask in (0, 1, 2, 4, 6, 7, 8, 9, 11, 13, 14, 15):

            def variant(a):
                live, stock = m.geometry(a)
                q = stock.copy()
                for j, u in enumerate(rows):
                    if mask & (1 << j):
                        q[u] = live[u]
                return q

            record("parts" + str(mask), variant)
        for n in chain:
            d, model = load(n, "bind")
            bank = read(ARCH / d["travel"] / "travel.json")
            meta[n] = digest(ARCH / n / "bind.json")
            record(n, lambda a: pose(m, a, d, model, bank))
        if results["parts15"] != results[last]:
            raise ValueError("Different ending")
    finally:
        m.close()
    sec = round(monotonic() - start, 2)
    write(
        out / "parts.json",
        dict(chain=chain, inputs=m.seal, files=meta, results=results, seconds=sec),
    )
    print(tag, sec, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--last", default="soften2")
    cli.add_argument("--level", type=int, default=2)
    run(**vars(cli.parse_args()))
