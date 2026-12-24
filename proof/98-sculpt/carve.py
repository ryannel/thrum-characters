"""Compare line relief before attachment to the common Multires hierarchy."""

from target import HOME, write, digest
from guides import traces
from meso import load, portrait
from likeness import reload
from multires import limit
from studio import save, board
from base import catmull, triangles
from harness.contact import crossings
from harness.elastic import all_halves, limit_operator
from harness.surface import ratio, adjacency, damp_foldovers
from harness.patch import subset
from harness.traced_relief import band
import numpy as np
import argparse, shutil, time


def store(src, out, layers, moving):
    for name in ["face.npz", "joints.npz", "blink.npz", "oral.npz"]:
        shutil.copyfile(src / name, out / name)
    for i, rec in enumerate(layers):
        path = src / f"level{i}.npz"
        if i not in moving:
            shutil.copyfile(path, out / path.name)
        else:
            np.savez(out / path.name, **rec)


def guard(positions, rest, q, d):
    t = all_halves(q)
    base = rest.copy()
    D = adjacency(q, len(rest))[2]
    move, damp = damp_foldovers(base, base + d, t, D, threshold=0.49)
    d = move - base
    op = limit_operator(q, len(rest))
    for i in range(5):
        a, b = damp_foldovers(positions, positions + op @ d, t, D, threshold=0.42)
        if b.min() > 0.999:
            break
        d *= b[:, None]
        damp *= b
    pred = positions + op @ d
    tri = triangles(q)
    info = dict(
        damped=int((damp < 1.0).sum()),
        minimum=float(ratio(positions, pred, t).min()),
        raw=int(len(crossings(base + d, tri))),
        limit=int(len(crossings(pred, tri))),
        motion_mm=np.percentile(np.linalg.norm(d, axis=1) * 1e3, [90, 99, 100])
        .round(3)
        .tolist(),
    )
    return d, pred, info


def run(
    label,
    source="tonal10",
    curves="traces",
    lids=1.0,
    lips=1.0,
    smile=1.0,
    levels=2,
    lower=1.0,
):
    report = dict(options=locals().copy())
    t = time.monotonic()
    out, src = HOME / label, HOME / source
    if src == out or levels not in (2, 3):
        raise ValueError("Check label and levels")
    out.mkdir(exist_ok=True, parents=True)
    layers, v, q, free, eyes = load(src)
    cams = reload(v, HOME / "lenses")
    paths, scale = traces(curves)
    if levels > 2:
        op, q = catmull(len(v), q)
        raw = op @ layers[-1]["v"]
        layers.append(dict(v=raw, q=q, delta=np.zeros_like(raw)))
        free = op @ free
        v = limit(raw, q)
    idx, quad = subset(q, v[:, 1] > v[747, 1] - 0.057, 2)
    gain = np.array([lids, lips, smile, lids * lower])
    delta, signal, taper = band(
        v[idx], quad, cams["front"], paths, scale, free[idx], gain
    )
    data = layers[-1]
    d, pred, quality = guard(v[idx], data["v"][idx], quad, delta)
    report["motion"] = quality
    report["parent"] = digest(src / "level2.npz")
    report["path"] = digest(HOME / curves / "curves.npz")
    print(label, quality, flush=True)
    save(
        board([portrait(v[idx], quad, eyes), portrait(pred, quad, eyes)]),
        out / "compare.jpg",
        1680,
    )
    if quality["minimum"] > 0.23 and not quality["limit"] and not quality["raw"]:
        data["v"][idx] += d
        data["delta"][idx] += d
        store(src, out, layers, {levels})
    report["seconds"] = time.monotonic() - t
    write(out / "carve.json", report)
    print("seconds", report["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--curves", default="traces")
    cli.add_argument("--source", default="tonal10")
    cli.add_argument("--levels", type=int, default=2)
    for key in ["lids", "lips", "smile", "lower"]:
        cli.add_argument("--" + key, type=float, default=1.0)
    run(**vars(cli.parse_args()))
