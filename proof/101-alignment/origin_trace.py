"""Identify the saved stage and control that first changed the measured profile."""

import argparse
import re
from time import monotonic
import numpy as np
from archive101 import CACHE
from target import read, write, HOME, SUBJECT
from cache100 import digest, valid
from outline_run import evidence, inputs, om, ps
from raster import raster
from base import triangles
from multires import limit
from harness.patch import subset
from perform import change, setup
from perform_views import Face
from lip_rings import BOOTH


def patches(f):
    v = f.L @ f.rest
    b = np.asarray(BOOTH)
    a = v[b[0, -1, 0]]
    center = f.seam[0]
    t = np.flatnonzero(
        (v[:, 1] > a[1] + 10) & (abs(v[:, 0] - center) < 10) & (v[:, 1] < a[1] + 45)
    )
    if not len(t):
        raise ValueError("Check rig landmarks")
    pivot = t[np.argmax(v[t, 2])]
    nose = t[(v[t, 2] > v[pivot, 2] - 1.6)]
    return dict(
        nose=nose,
        tip=np.array([pivot]),
        upper=np.unique(b[:, 5:9, :3]),
        lower=np.unique(b[:, 4:8, -3:]),
    )


def contributions(f):
    """Sum actual active key coefficients on the same material patches.
    Keep any mismatch against evaluated geometry as a separate residual.
    """
    m = len(f.rest)
    recipes = read(f.src / "recipes.json")["actions"]
    regions = patches(f)

    def sample(d):
        c = f.L @ d
        return {name: c[ids].mean(0).tolist() for name, ids in regions.items()}

    def active():
        return {g.name: float(g.value) for g in f.keys[1:] if g.value}

    neutral = change(f.keys, {})[:m] + f.origin
    start = active()
    posed = {}
    for k, item in recipes.items():
        live = change(f.keys, item["controls"])[:m] + f.origin
        end = active()
        channels = {}
        predicted = neutral.copy()
        for key in sorted(set(start) | set(end)):
            w = end.get(key, 0.0) - start.get(key, 0.0)
            if abs(w) < 1.0e-7:
                continue
            add = w * f.part(key)
            predicted += add
            channels[key] = dict(weight=w, fields=sample(add))
        posed[k] = dict(
            channels=channels,
            other=sample(live - predicted),
            measured=sample(live - neutral),
        )
    return dict(
        regions={k: v.tolist() for k, v in regions.items()},
        rest=sample(neutral),
        poses=posed,
    )


def subdivision(file):
    with np.load(file) as row:
        v, q = row["v"] * 1000.0, row["q"]
    # Generous crop of the prior meshing stages. Do not mix the open
    # rim of the crop into the measured anterior surface.
    mask = (
        (v[:, 1] > v[747, 1] - 64)
        & (v[:, 1] < v[294, 1] + 56)
        & (v[:, 2] > v[294, 2] - 114)
    )
    ix, local = subset(q, mask, 2)
    return limit(v[ix], local), triangles(local)


def lineage(
    tag,
    master="teeth2",
    setting="origin2",
    skull_tag="skullcheck3",
    shared="commonfix1",
    levels=(),
    masters=(),
):
    info, cameras, records, skull = evidence(setting, skull_tag, shared)
    out = CACHE / valid(tag)
    out.mkdir()
    tick = monotonic()
    test = {k: inputs(records[k], skull, k, "smile") for k in ("left", "right")}
    lenses = cameras["recorded"]

    def probe(v, t):
        sides = {}
        for k, r in test.items():
            plane = r["plane"]
            p = plane.clip(lenses[k].project(v))
            hit = raster(p, t, *plane.size)[0]
            cut = ps.boundary(hit >= 0, r["side"])
            m = om.measure(cut, cut, plane.step, r["seed"])
            sides[k] = {a: m[a] for a in ("rest", "main", "bands", "complete")}
        return sides

    result = dict(actor=info["actor"], setting=setting, steps=[])

    def append(label, file, v, t, level):
        sides = probe(v, t)
        result["steps"].append(
            dict(name=label, level=level, sha=digest(file), sides=sides)
        )
        print(
            label,
            level,
            [
                (
                    np.round(
                        [
                            m["main"][key]
                            for key in ("neutral", "lower", "neutral_span")
                        ],
                        2,
                    ).tolist()
                    if m["complete"]
                    else None
                )
                for m in sides.values()
            ],
            flush=True,
        )

    for spec in levels:
        label, number = spec.split("/")
        i = int(number)
        if i not in range(5):
            raise ValueError("Check level")
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,49}", label):
            raise ValueError("Check archived layer")
        file = HOME / label / f"level{i}.npz"
        append(label, file, *subdivision(file), i)
    src = read(HOME / valid(master) / "recipes.json")["options"]["src"]
    with np.load(HOME / valid(src) / "basis.npz") as data:
        offset = np.array([0, float(data["ground"]), 0])
    for label in [*masters, master]:
        d = HOME / valid(label)
        keys, _, _, t, r = setup(d, 1)
        v = change(keys, {}) + offset
        append(label, d / SUBJECT.blend, v, t[r == 0], 1)
    f = Face(master, skull["records"])
    result.update(
        master=master, controls=contributions(f), elapsed=round(monotonic() - tick, 2)
    )
    write(out / "lineage.json", result)
    print("Elapsed", result["elapsed"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="teeth2")
    cli.add_argument("--setting", default="origin2")
    cli.add_argument("--skull-tag", default="skullcheck3")
    cli.add_argument("--shared", default="commonfix1")
    cli.add_argument("--levels", nargs="*", default=[])
    cli.add_argument("--masters", nargs="*", default=[])
    lineage(**vars(cli.parse_args()))
