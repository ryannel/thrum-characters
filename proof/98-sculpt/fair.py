"""Mask-aware curvature correction on a complete body. No colour used as relief."""

import argparse
import time
import numpy as np
from target import HOME, digest, write, read
from bind import load
from relief import instrument, metrics
from withhold import summary
from base import triangles, ramp, normals, catmull
from harness.infill import clearance
from harness.fair import fair, projected, patch, intrinsic, curvature
from harness.surface import ratio, adjacency, body_quads
from harness.elastic import all_halves
from harness.contact import crossings
from multires import limit
from studio import save, render, board


def judge(orig, y, q, select, edge):
    movement = np.linalg.norm(y - orig, axis=1) * 1.0e3
    k = curvature(y, q)
    a, b, d = adjacency(q, len(y))
    interior = select[a] & select[b]
    margin = edge[a] & edge[b]
    high = np.abs(d @ k)

    def stats(x):
        return np.percentile(x, [50, 90, 99, 100]).round(4).tolist()

    return dict(
        contacts=int(len(crossings(y, triangles(q)))),
        area=float(ratio(orig, y, all_halves(q)).min()),
        mm=stats(movement[select]),
        curvature=stats(np.abs(k[select])),
        outer=stats(high[margin]),
        jumps=stats(high[interior]),
    )


def gallery(variants, q):
    f = triangles(q)
    result = []
    for a, h, light in [(-18, -5, 69), (37, 9, -71), (-72, 10, 53), (-143, 1, 71)]:
        result.append(
            [
                render(
                    v * 1000,
                    f,
                    [0, 1241, 32],
                    size=(520, 605),
                    span=711,
                    yaw=a,
                    pitch=h,
                    light=light,
                )
                for v in variants
            ]
        )
    return result


def run(
    label,
    source="plated",
    radius=(7, 12, 17),
    retain=0.80,
    skirt=29.0,
    cap=4.0,
    quality=1.0,
    level=2,
):
    started = time.monotonic()
    out, src = HOME / label, HOME / source
    if out == src or len(radius) > 6 or level not in (0, 1, 2, 3) or skirt < 5:
        raise ValueError("Check settings")
    out.mkdir(exist_ok=True, parents=True)
    file = src / ("level%d.npz" % level)
    stats = dict(
        parent=digest(file),
        source=source,
        level=level,
        fingerprint=read(HOME / "lock.json")["fingerprint"],
        retain=retain,
        skirt=skirt,
        quality=quality,
        cap=cap,
        variants={},
    )
    fit, x = load()
    obs = instrument(fit, x)
    z = np.load(file)
    raw, q = z["v"], z["q"]
    v = limit(raw, q)
    # A hand in front of the hip can overlap the coverage mask in a profile.
    # Require anatomical eligibility as well as an image-space observation.
    body_names = {"Hips", "Spine", "Spine1", "Spine2", "LeftUpLeg", "RightUpLeg"}
    region = fit.space.skin[
        :, [i for i, n in enumerate(fit.space.bones) if n in body_names]
    ].sum(1)
    control = body_quads()
    for _ in range(level):
        op, control = catmull(len(region), control)
        region = op @ region
    if not np.array_equal(q, control):
        raise ValueError("Check rig topology")
    k = projected(v, q, obs) * ramp(0.3, 0.7, region)
    dist = intrinsic(v, q, k > 0.17, (skirt + 4.0) * 0.001)
    weight = ramp(skirt * 0.001, skirt * 0.0004, dist) * ramp(0.15, 0.55, region)
    idx, sub = patch(q, weight, 5)
    print(
        "patch",
        len(idx),
        "of",
        len(v),
        "elapsed",
        round(time.monotonic() - started, 2),
        flush=True,
    )
    support = clearance(
        v[idx], normals(v[idx], sub), weight[idx], adjacency(sub, len(idx))[2], 0.013
    )
    weight[idx] *= support
    select = (dist[idx] < 0.011) & (support > 0.8)
    edge = select & (dist[idx] > 0.001)
    variants = []
    names = []
    for mm in [0, *radius]:
        entry = {"radius": mm}
        v1 = raw.copy()
        if mm:
            for j in range(2):
                use = limit(v1, q)[idx]
                y = fair(
                    use,
                    sub,
                    weight[idx],
                    mm * 0.001,
                    retain,
                    quality if j == 0 else 0.60 * quality,
                    cap,
                )
                v1[idx] += y - use
        y = limit(v1, q)
        entry.update(judge(v[idx], y[idx], sub, select, edge))
        entry["raw_contacts"] = len(crossings(v1[idx], triangles(sub)))
        entry["training"] = summary(metrics(y, q, obs))
        entry["leak_mm"] = float(np.max(abs(v1[weight == 0] - raw[weight == 0])) * 1000)
        print(mm, entry, flush=True)
        if entry["contacts"] or entry["raw_contacts"] or entry["area"] < 0.4:
            raise ValueError("Contact check")
        key = "r%s" % (str(float(mm)).removesuffix(".0"))
        path = out / (key + ".npz")
        np.savez(path, idx=idx, q=sub, weight=weight[idx], delta=v1[idx] - raw[idx])
        stats["variants"][key] = dict(entry, sha256=digest(path))
        variants.append(y)
        names.append("Original" if not mm else ("%s mm" % mm))
    save(
        board(
            gallery(variants, q),
            names,
            title="ORLA     /     E       •       Form under a coverage mark",
        ),
        out / "relight.jpg",
        2100,
    )
    stats["seconds"] = time.monotonic() - started
    write(out / "fair.json", stats)
    print("seconds", stats["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--source", default="plated")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--radius", nargs="+", type=float, default=[7.0, 12.0, 17.0])
    cli.add_argument("--retain", type=float, default=0.80)
    cli.add_argument("--skirt", type=float, default=29.0)
    cli.add_argument("--cap", type=float, default=4.0)
    cli.add_argument("--quality", type=float, default=1.0)
    run(**vars(cli.parse_args()))
