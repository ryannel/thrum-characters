"""Reproduce the failed compound pose and selectively remove only a single contribution."""

import argparse
from time import monotonic
import numpy as np
from socket105 import (
    opened,
    ACTORS,
    valid,
    write,
    OUT,
    read,
    checksum,
    state,
    aim,
    setpose,
    bpy,
    evaluated,
    classify,
    by_type,
    Contacts,
    apertures,
)


def isolate(folder, actor, level, rows):
    cfg, body, rig, keys = opened(folder, actor, True, level)
    base, t, r = evaluated(1)
    center = base[np.unique(t[r == 2])].mean(0)
    box = np.all(np.abs(base - center) < [62.0, 27.0, 46.0], axis=1)
    sub = np.any(box[t], axis=1) | ((r >= 1) & (r <= 3))
    ns = int(np.sum(r == 0))
    sub[:ns] = np.repeat(sub[:ns].reshape(-1, 2).any(1), 2)
    ids = np.unique(t[sub])
    fixed = np.searchsorted(ids, t[sub])
    region = r[sub]
    cases = []
    with Contacts(base[ids], fixed) as tree:
        for i, row in enumerate(rows):
            if not (row["static"] or row["evaluated"] or row["leak"]):
                continue
            k = row["action"]
            ctrl = state(
                cfg["recipes"][k]["controls"] if k != "rest" else cfg.get("rest", {}),
                row["yaw"],
                row["pitch"],
                row["blink"],
            )
            readouts = {}
            for key, amount in [
                ("all", 1.0),
                ("bone", 0.0),
                ("eyeSquint", 0.0),
                ("cheekSquint", 0.0),
                ("brow", 0.0),
                ("eyeLook", 0.0),
                ("eyeLook", 0.5),
                ("eyeLookUp", 0.5),
                ("eyeLookOut", 0.0),
                ("eyeLookIn", 0.0),
            ]:
                weights = {
                    n: a * amount if n.startswith(key) else a for n, a in ctrl.items()
                }
                setpose(rig, keys, weights)
                aim(rig, {} if key == "bone" else ctrl)
                bpy.context.view_layer.update()
                p = evaluated(1, False)[ids].astype(float)
                pair = classify(region, tree.pairs(p))[0]
                hit = by_type(region, pair)
                if key == "all" and hit != row["static"]:
                    raise ValueError("Check replay")
                site = p[fixed[pair]].mean(axis=(1, 2)) - center
                ext = (
                    np.percentile(site, [0, 100], axis=0).tolist() if len(site) else []
                )
                readouts[key + str(amount)] = dict(
                    hit=hit, extent=ext, aperture=apertures(p, fixed, region, center)
                )
            cases.append(dict(index=i, action=k, weights=ctrl, diagnostic=readouts))
    return cases


def run(tag, source="socket4"):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    folder = OUT / valid(source)
    raw = read(folder / "pair.json")["cast"]
    allrows = {}
    for actor in ACTORS:
        for label, record in raw[actor].items():
            if not label.startswith("optical"):
                continue
            level = int(label[-1])
            cases = isolate(folder, actor, level, record["rows"])
            for c in cases:
                print(
                    actor,
                    level,
                    c["action"],
                    c["index"],
                    [sum(v["hit"].values()) for v in c["diagnostic"].values()],
                    np.round(c["diagnostic"]["all1.0"]["extent"], 1).tolist(),
                    flush=True,
                )
            allrows[actor + label] = cases
    write(
        out / "cause.json",
        dict(
            pin=checksum(folder / "pair.json"),
            cases=allrows,
            seconds=round(monotonic() - start, 2),
        ),
    )
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="socket4")
    run(**vars(cli.parse_args()))
