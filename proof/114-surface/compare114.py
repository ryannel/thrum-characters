"""Cross-density material check between two independently reloaded portraits."""

import argparse
from time import monotonic
import numpy as np
from scipy.spatial import cKDTree
from check106 import load, OUT as CLIPS
from install114 import weights, OUT, HOME, read, valid, digest, write, volume, closed
from harness.limit_fit import Limit, material_points
from inspection.take_difference import matching, difference


def surface(m):
    t = m["tri"][m["part"] == 5]
    z = np.unique(t)
    if not len(z) or not np.all(np.diff(z) == 1):
        raise ValueError("Check tongue range")
    t = t - z[0]
    closed(t, len(z))
    return z, t


def flatten(x):
    return x.transpose(1, 0, 2).reshape(x.shape[1], -1)


def expand(x):
    return x.reshape(len(x), -1, 3).transpose(1, 0, 2)


def peak(x, y):
    # Bound memory when validating an unchanged frame outside the region.
    return max(
        float(
            np.max(np.linalg.norm(x[i : i + 12].astype(float) - y[i : i + 12], axis=-1))
        )
        for i in range(0, len(x), 12)
    )


def provenance(tag, reader):
    path = CLIPS / valid(tag)
    report = read(path / (reader + "_check.json"))
    if (
        report["decoded"] != digest(path / (reader + ".json"))
        or not report["passed"]
        or report["failed"]
    ):
        raise ValueError("Check playback and contact evidence")
    return digest(path / (reader + "_check.json"))


def align(a, b):
    layer = read(HOME / valid(b[1]["master"]) / "master.json")
    desc = layer["tongue_surface"]
    seal, q, w = weights(desc["fit"])
    if (
        desc["prior"] != a[1]["file"]
        or desc["parent"] != a[1]["master"]
        or seal["file"] != desc["prior"]
        or layer["sha256"] != b[1]["file"]
        or desc["decision"] != digest(OUT / desc["fit"] / "result.json")
        or any(seal[k] != desc[k] for k in ("level", "steps"))
    ):
        raise ValueError("Mismatch in fit provenance")
    m, n = a[2], b[2]
    u, t = surface(m)
    v, f = surface(n)
    L = Limit(len(u), q, seal["level"])
    chart = L.apply(a[3][0, u], w, seal["steps"])
    dist, order = cKDTree(chart).query(b[3][0, v])
    if len(v) != len(chart) or len(np.unique(order)) != len(v) or dist.max() > 0.0015:
        raise ValueError("No neutral bijection")
    # Use the neutral match once. Never reassign a site to a nearby moving one.
    lookup = np.r_[
        np.arange(u[0]),
        v[np.argsort(order)[: len(u)]],
        np.arange(v[-1] + 1, len(n["neutral"])),
    ]
    if len(lookup) != len(m["neutral"]) or len(set(lookup)) != len(lookup):
        raise ValueError("Changed material point order")
    matching(
        a[1:3], (b[1], dict(n, **{k: n[k][lookup] for k in ("roots", "soft", "joint")}))
    )
    free = m["part"] != 5
    new = n["part"] != 5
    if not np.array_equal(lookup[m["tri"][free]], n["tri"][new]) or any(
        not np.array_equal(m[k][free], n[k][new]) for k in ("part", "side", "slot")
    ):
        raise ValueError("A different surface changed")
    old = flatten(a[3][:, u])
    p = old.copy()
    for _ in range(seal["steps"]):
        p += old - L.L @ p
    predicted = expand((L.surface @ (old + w[:, None] * (p - old)))[order])
    live = peak(predicted, b[3][:, v])
    if live > 0.0015:
        raise ValueError(("Motion does not follow the neutral stencil", live))
    other = np.setdiff1d(np.arange(len(lookup)), u)
    rest = peak(a[3][:, other], b[3][:, lookup[other]])
    if rest > 0.0005:
        raise ValueError(("Unexpected change outside tongue", rest))
    info = dict(
        decision=desc["decision"],
        master=a[1]["master"],
        revision=b[1]["master"],
        samples=len(a[-1]),
        sites=[len(u), len(v)],
        correspondence=float(dist.max()),
        live_stencil=live,
        live_outside=rest,
    )
    return lookup, material_points(L, t)[order], info


def values(a, b, lookup, rules):
    u, t = surface(a[2])
    v, f = surface(b[2])
    lifted = np.empty(b[-1].shape, dtype=float)
    lifted[:, lookup] = a[-1]
    lifted[:, v] = expand(rules @ flatten(a[-1][:, u]))
    mask = np.ones(len(b[2]["neutral"]), bool)
    mask[v] = False
    outside = peak(lifted[:, mask], b[-1][:, mask])
    if outside > 0.0802:
        raise ValueError("Outside change exceeds two export budgets")
    fields = {}
    report = dict(decoded_outside=outside)
    for k, rel, limit in [("form", False, 2.5), ("motion", True, 0.55)]:
        data, desc = difference(lifted, b[-1], relative=rel, limit=limit)
        fields[k] = (data, desc)
        report[k] = dict(
            peak=max(desc["peak"]),
            sample=int(np.argmax(desc["peak"])),
            rms=float(np.mean(np.square(desc["rms"])) ** 0.5),
        )
    return fields, report


def volumes(x, z, t):
    v = np.array([volume(p[z].astype(float), t) for p in x])
    return dict(
        rest=float(v[0]),
        peak=float(abs(v / v[0] - 1).max()),
        mean=float(abs(v / v[0] - 1).mean()),
    )


def run(tag, before, after):
    out = OUT / valid(tag)
    out.mkdir()
    start = monotonic()
    report = {}
    for reader in ("three", "blender"):
        files = [provenance(c, reader) for c in (before, after)]
        a, b = load(before, reader), load(after, reader)
        lookup, rules, info = align(a, b)
        _, result = values(a, b, lookup, rules)
        report[reader] = dict(
            **info,
            **result,
            files=files,
            volume=[volumes(c[-1], *surface(c[2])) for c in (a, b)]
        )
        print(reader, info, result, flush=True)
        del a, b
    seconds = round(monotonic() - start, 2)
    write(
        out / "transfer.json",
        dict(clips=[before, after], readers=report, seconds=seconds),
    )
    print(tag, seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("before")
    cli.add_argument("after")
    run(**vars(cli.parse_args()))
