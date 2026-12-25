"""Find a continuous lift of the tongue blade between opposing incisal edges."""

from time import monotonic
import argparse
import numpy as np
from bind107 import Stage
from trace107 import load, masks, tally, forbidden
from data107 import valid, write, digest, OUT
from inspection.contacts import Contacts
from harness.lingual_volume import volume, closed


def blade(x, span):
    if not 0.2 <= span <= 0.9 or np.ptp(x[:, 2]) < 20.0:
        raise ValueError("Check tongue")
    u = (x[:, 2].max() - x[:, 2]) / np.ptp(x[:, 2])
    f = np.clip((span - u) / (0.7 * span), 0.0, 1.0)
    return f * f * (3.0 - 2.0 * f)


def search(s, span, step, limit):
    m = s.m
    t = m["tri"]
    z = m["tongue"]
    tags = masks(m)
    T = t[tags == 7] - z[0]
    closed(T, len(z))
    v = s.position(0)
    w = blade(v[z], span)
    idx = [i for i, n in enumerate(s.names) if n.startswith("path/tongueOut/")]
    if len(idx) < 15:
        raise ValueError("Missing trajectory")
    k = s.doc["report"]["channels"].index(["tongueOut"] * 2)
    positions = [s.position(i) for i in idx]
    # The tongue and teeth have the same topology at all skin resolutions.
    # Derive a dental-safe range here and retest tissue separately on the host.
    active = tags >= 5
    tri = t[active]
    tag = tags[active]
    rows = []
    with Contacts(m["rest"], tri) as tree:
        for lift in np.arange(0.0, limit + 1.0e-5, step):
            bad = {}
            volumes = []
            for i, p in zip(idx, positions, strict=True):
                x = p.copy()
                x[z, 1] += w * lift * s.F[i, k]
                hit = forbidden(tree.pairs(x), tag)
                if len(hit):
                    bad[s.names[i]] = tally(hit, tag)
                volumes.append(volume(x[z], T))
            rows.append(
                dict(mm=float(lift), failures=bad, range=[min(volumes), max(volumes)])
            )
    ok = np.flatnonzero([not r["failures"] for r in rows])
    if len(ok) < 3 or ok[-1] == len(rows) - 1 or np.any(np.diff(ok) != 1):
        raise ValueError("No bounded interval for the tongue")
    pick = int(ok[len(ok) // 2])
    lift = rows[pick]["mm"]
    D = s.model["shape"].copy()
    D[k, z, 1] += w * lift
    report = dict(
        channel=k,
        span=span,
        step=step,
        samples=rows,
        interval=[rows[ok[0]]["mm"], rows[ok[-1]]["mm"]],
        selected=lift,
        neutral=volume(v[z], T),
    )
    return D, report


def run(tag, src="extend2", span=0.51, step=0.25, limit=6.0):
    if not 0.05 <= step <= 0.5 or not 1 <= limit <= 10.0:
        raise ValueError("Check range")
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    prior, x = load(src, "bind")
    a = Stage(src, prior["travel"])
    D, record = search(a, span, step, limit)
    np.savez_compressed(out / "bind.npz", **dict(x, shape=D))
    write(
        out / "bind.json",
        dict(
            prior,
            parent=src,
            parent_sha=digest(OUT / src / "bind.json"),
            blade=record,
            file=digest(out / "bind.npz"),
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, record["interval"], record["selected"], round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--src", default="extend2")
    cli.add_argument("--span", type=float, default=0.51)
    cli.add_argument("--step", type=float, default=0.25)
    cli.add_argument("--limit", type=float, default=6.0)
    run(**vars(cli.parse_args()))
