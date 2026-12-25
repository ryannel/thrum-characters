"""Identify the controls responsible for shifting the nearest part of the crown."""

from itertools import product
from time import monotonic
import argparse
import numpy as np
from origin112 import Transfer, CENTRAL, probe, cards, OUT, valid, write
from harness.crown_chain import Chain
from harness.paired_bite import transfer


def aligned(tx, v):
    # Remove pure translations about the same central pair. This has no
    # effect on any distance, direction, or contact height in this test.
    ids = np.isin(tx.low.owners, (-1, 1))
    u = tx.base[tx.moving]
    delta = (u[ids] - v[ids]).mean(0)
    q = tx.base.copy()
    q[tx.moving] = v + delta
    return q, delta


def options(tx):
    chain = Chain(
        tx.original[tx.moving], None, None, mode="lift", layout=tx.low, cap=tx.high.cap
    )
    all_local = set(range(6, 15))
    if tx.high.names[6:] != [
        "incisors",
        "corner",
        "back",
        "anterior",
        "posterior",
        "differential",
        "lift",
        "flare",
        "vertical",
    ]:
        raise ValueError("Check controls")
    for title, ids in (
        ("Current", ()),
        ("No incisor turn", (6,)),
        ("No curvature", (6, 7, 8)),
        ("No size", (9, 10, 11, 14)),
        ("No flare", (13,)),
        ("No lift", (12,)),
        ("Turn alone", all_local - {6}),
        ("Global only", all_local),
    ):
        v = tx.x.copy()
        v[list(ids)] = 0
        q, d = aligned(tx, transfer(tx.high, v, tx.low))
        yield title, q, v, d
    for basis, level in product(("Shared", "Lower"), np.linspace(0, 1, 11)):
        v = tx.x.copy()
        # Sweep the physical turn angle linearly, without duplicating a
        # coefficient saturated by the bounded tanh response.
        v[6] = np.arctanh(level * np.tanh(v[6] * 0.42)) / 0.42
        p = chain.apply(v) if basis == "Lower" else transfer(tx.high, v, tx.low)
        q, d = aligned(tx, p)
        yield basis + " %d" % round(level * 100), q, v, d


def run(tag):
    out = OUT / valid(tag)
    out.mkdir()
    t = monotonic()
    tx = Transfer()
    items = {}
    data = {}
    for title, q, v, d in options(tx):
        if title == "Current" and np.max(abs(tx.base - q)) > 5.0e-5:
            raise ValueError("Check transfer")
        result = probe(q, tx.ts)
        if title in (
            "Current",
            "No incisor turn",
            "Turn alone",
            "Global only",
            "Lower 100",
        ):
            items[title] = q
        r = result[str((-1, 1))]
        data[title] = dict(probes=result, x=v.tolist(), shift=d.tolist())
        print(
            title,
            *(round(f, 4) for f in (r["z"], r["bins"][0], r["plane"])),
            flush=True
        )
    cards(out, tx.ts, items, {k: r["probes"] for k, r in data.items()})
    sec = round(monotonic() - t, 2)
    write(
        out / "ablation.json",
        dict(source=tx.seal, controls=tx.high.names, rows=data, seconds=sec),
    )
    print(tag, sec)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(**vars(cli.parse_args()))
