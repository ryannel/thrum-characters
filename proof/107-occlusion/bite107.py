"""Couple the lower dentition to a new upper row using the original articulation."""

from time import monotonic
from collections import Counter
import argparse
import numpy as np
from types import SimpleNamespace
from data107 import valid, write, read, source, digest, OUT
from harness.dental_surface import Arch
from harness.crown_chain import Chain, Layout
from harness.paired_bite import fit_bite, transfer, contact_pairs, separate
from inspection.contacts import Contacts


def jaws(p):
    z = SimpleNamespace(**p)
    a = Arch.from_open(z)
    up = a.idx[~a.moving]
    if not np.array_equal(up, p["points"]):
        raise ValueError("Check upper")
    ok = a.moving[a.tri[:, 0]]
    j, tri = np.unique(a.tri[ok], return_inverse=True)
    t = tri.reshape(-1, 3)
    if not np.array_equal(j, np.flatnonzero(a.moving)):
        raise ValueError("Check lower assembly")
    lab = np.where(a.material[ok] == 6, a.slots[ok] - 20, 0)
    return a, t, lab


def read_fit(f, start, key):
    here = OUT / valid(start)
    d = read(here / "fits.json")
    if d["inputs"] != f.meta["seal"] or d["file"] != digest(here / "fits.npz"):
        raise ValueError("Check fit receipt")
    r = d["results"][key]
    v, t, l = f.arch(r["mesh"])
    upper = Chain(v + r["offset"], t, l, mode=r["kind"], cap=r["cap"])
    b = np.array([r["fit"]["params"][s] for s in upper.names])
    p = upper.apply(b)
    with np.load(here / "fits.npz") as file:
        if np.max(abs(p - file[key])) > 1.0e-6:
            raise ValueError("Invalid arch replay")
    return upper, b


def check(arc, tree, v, poses):
    rows = {}
    d = v - arc.rest
    for name, p in poses.items():
        now = p[arc.idx] + arc.motion(d, arc.placement(p))
        hits, bad = contact_pairs(arc, tree, now)
        count = Counter()
        for i, j in hits:
            count[str(int(arc.slots[i]) - 20) + "/" + str(int(arc.slots[j]))] += 1
        rows[name] = dict(opposite=len(hits), same=len(bad), sites=dict(count))
    return rows


def run(
    tag, start="chain3", source_name="fields1", host="slip3", lens="cam_inspect1c7"
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    f = source(source_name)
    p = f.poses[host]
    arc, t, lab = jaws(p)
    low = Layout.from_mesh(arc.rest[arc.moving], t, lab)
    states = {k: p[k] for k in ["neutral", "action"]}
    report = {}
    data = {}
    with Contacts(arc.rest, arc.tri) as tree:
        print("starting", check(arc, tree, arc.rest, states))
        for kind, cap in [
            ("turn", 14),
            ("scale", 14),
            ("lift", 14),
            ("lift", 8),
            ("lift", 22),
        ]:
            key = f"contour3_{lens}_{kind}_{cap}_all"
            top, b = read_fit(f, start, key)
            high = top.apply(b)
            for style in ("untouched", "direct", "coupled", "settled"):
                x = (
                    arc.rest[arc.moving]
                    if style == "untouched"
                    else transfer(top, b, low, spacing=style != "direct")
                )
                q = fit_bite(arc, high, x)
                delta = np.zeros(3)
                if style == "settled":
                    q, delta, _ = separate(arc, tree, q, states)
                rows = check(arc, tree, q, states)
                name = kind + str(cap) + "_" + style
                data[name] = q
                report[name] = dict(
                    states=rows,
                    delta=delta.tolist(),
                    peak=float(np.linalg.norm(q - arc.rest, axis=1).max()),
                )
                print(
                    name,
                    [r["opposite"] for r in rows.values()],
                    rows["neutral"]["same"],
                    round(report[name]["peak"], 1),
                    delta.round(3),
                    flush=True,
                )
    np.savez_compressed(out / "jaws.npz", index=arc.idx, **data)
    write(
        out / "jaws.json",
        dict(
            source=source_name,
            inputs=f.meta["seal"],
            prior=start,
            host=host,
            lens=lens,
            results=report,
            file=digest(out / "jaws.npz"),
            seconds=round(monotonic() - tick, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--start", default="chain3")
    run(**vars(cli.parse_args()))
