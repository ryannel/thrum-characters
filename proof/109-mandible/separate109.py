"""Separate jaw travel from the response of skin and tongue at identical view bearings."""

from time import monotonic
import argparse
import numpy as np
from poses109 import OUT, valid, digest, write, load
from local108 import Model, STEP
from trace107 import tally
from inspection.visibility import dice
from mouth import GROUPS
from inspection.tooth_depth import order
from jaw108 import board


def pose(model, record, index, mode):
    m = model.m
    rest = model.s.position(model.s.names.index("rest"))
    d = record["d"]
    x = rest + d[0]
    p = rest + d[index]
    if mode == "live":
        return p
    if mode not in ("row", "inside", "rigid", "exterior"):
        raise ValueError("Check intervention")
    y = x.copy()
    if mode != "exterior":
        y[m["teeth"]] = p[m["teeth"]]
    else:
        y[m["skin"]] = p[m["skin"]]
    u = m["tongue"]
    if mode == "inside":
        y[u] = p[u]
    if mode == "rigid":
        g = m["teeth"][m["moving"]]
        y[u] = (x[u] - x[g].mean(0)) @ record["R"][0].T @ record["R"][index] + p[
            g
        ].mean(0)
    return y


def material(v, s, labels):
    ref = v.z
    stats = {}
    for name, codes in GROUPS.items():
        region = np.isin(labels, codes)
        core = ref[name + "_core"]
        n = int(core.sum())
        blocked = name in v.exclude or (
            name in ["lower_teeth", "upper_teeth"] and "enamel" in v.exclude
        )
        stats[name] = dict(
            dice=dice(region, ref[name + "_likely"]),
            area=float(region.sum() * STEP**2),
            recall=float((core & region).sum() / n) if n else None,
            weight=0.0 if blocked or n * STEP**2 < 4.0 else 1.0,
        )
    result = dict(fields=stats)
    if v.sign:
        q = v.trace(s.part > 0)
        result["profile"] = float(np.mean(q**2) ** 0.5)
    return result


def records(m, a, p, split=None):
    item = {}
    for k, v in m.views[a].items():
        s, lab = m.project(v, p)
        item[k] = material(v, s, lab)
        if split is not None:
            tri, ids = split
            h = board(v, p, tri, ids)
            positive = v.z["lower_teeth_core"]
            seen = s.part == 6
            q = np.abs(h)
            item[k]["ranks"] = {
                role: np.bincount(q[mask], minlength=8).tolist()
                for role, mask in [
                    ("positive", positive),
                    ("seen", seen),
                    ("matched", seen & positive),
                ]
            }
    return item


def assess(m, a, p, split):
    q = m.hits(p)
    contacts = tally(q, m.part) if len(q) else {}
    fields = records(m, a, p, split)
    return dict(contacts=contacts, views=fields)


def aggregate(items, exclude=None):
    scores = {}
    for name in GROUPS:
        values = []
        for k, r in items.items():
            f = r["fields"][name]
            if k != exclude and f["weight"]:
                values.append(f["dice"])
        if values:
            scores[name] = float(np.mean(values))
    return scores


def summary(states):
    rows = [aggregate(t["views"]) for t in states]
    fields = ["lower_teeth", "opening", "enamel", "lip_band", "tongue"]
    clean = {}
    for k in rows[0]:
        s = [q[k] for q in rows]
        j = int(np.argmax(s))
        acceptable = [i for i, t in enumerate(states) if not t["contacts"]]
        if acceptable:
            choice = max(acceptable, key=lambda i: s[i])
            clean[k] = dict(index=choice, value=s[choice])
    use = [k for k in fields if k in rows[0]]

    def pick(values):
        return int(np.argmax([np.mean([q[k] for k in use if k in q]) for q in values]))

    best = pick(rows)
    leave = {}
    for v in states[0]["views"]:
        scores = [aggregate(t["views"], exclude=v) for t in states]
        if not any(k in scores[0] for k in use):
            continue
        j = pick(scores)
        held = [aggregate({v: states[i]["views"][v]}) for i in [0, j]]
        leave[v] = dict(index=j, held=held)
    return dict(scores=rows, best=best, clear=clean, omission=leave)


def run(tag, cache, modes=("live", "row", "inside", "rigid", "exterior")):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    d, db = load(cache)
    m = Model(d["src"], d["travel"])
    if m.seal["geometry"] != d["shape"] or m.seal["motion"] != d["motion"]:
        raise ValueError("Rig changed")
    t = m.t[m.part == 6]
    split = (t, order(m.m["rest"], t)[0])
    result = {}
    try:
        for a, z in db.items():
            result[a] = {}
            base = assess(m, a, pose(m, z, 0, "live"), split)
            if base["contacts"]:
                raise ValueError("Initial pose is not clear")
            for mode in modes:
                poses = [base] + [
                    assess(m, a, pose(m, z, j, mode), split)
                    for j in range(1, len(z["d"]))
                ]
                row = summary(poses)
                result[a][mode] = dict(t=z["t"].tolist(), summary=row, states=poses)
                j = row["best"]
                print(
                    a,
                    mode,
                    round(z["t"][j], 3),
                    [
                        round(row["scores"][j].get(k, -1), 3)
                        for k in ("lower_teeth", "opening", "enamel")
                    ],
                    poses[j]["contacts"],
                    round(monotonic() - tick, 2),
                    flush=True,
                )
    finally:
        m.close()
    write(
        out / "audit.json",
        dict(
            cache=cache,
            source=digest(OUT / cache / "study.json"),
            targets=m.seal,
            results=result,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("cache")
    cli.add_argument(
        "--modes", nargs="+", default=["live", "row", "inside", "rigid", "exterior"]
    )
    run(**vars(cli.parse_args()))
