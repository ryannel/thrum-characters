"""Separate an anterior volume correction from measured local surface gradients."""

from target import HOME, read, write, digest
from likeness import reload, check, power
from harness.patch import Tracked, subset
from harness.surface import (
    adjacency,
    surface_spacing,
    ratio,
    linear,
    visible,
    damp_foldovers,
)
from harness.contact import crossings, relax
from conform import islands, mirror, LID
from lip_rings import BOOTH
from base import ramp, catmull, normals, triangles
from relief import integrate
from studio import save, render, board
from scipy import sparse
from scipy.spatial import cKDTree
from raster import sample
from multires import limit
import numpy as np
import argparse, time, shutil


def motion_region(v, q):
    f, ft, tag = islands()
    if not np.array_equal(f, q):
        raise ValueError("Check body topology")
    external = np.zeros(len(v))
    external[np.unique(q[tag == 0])] = 1.0
    apron = ramp(v[747, 1] - 0.058, v[747, 1] + 0.026, v[:, 1])
    other = power(v) * ramp(v[747, 1] - 0.042, v[747, 1] - 0.022, v[:, 1])
    external = np.maximum(
        external, other * ramp(v[747, 1] - 0.006, v[747, 1] - 0.026, v[:, 1])
    )
    free = np.maximum(0.68 * (1 - apron), external) * power(v)
    opening = np.r_[LID, mirror()[LID], BOOTH[0][2], BOOTH[1][2]]
    hollow = np.unique(q[np.isin(tag, [1, 3, 6])])
    free[hollow] = 0.0
    distance = cKDTree(v[opening]).query(v)[0]
    free *= ramp(0.0009, 0.0065, distance)
    free *= 1 - 0.15 * ramp(0.055, 0.078, abs(v[:, 0]))
    return free


def prior(v, q, lens, folder, nose):
    cache = read(folder / "prior.json")
    if (
        digest(folder / "prior.npz") != cache["cache"]
        or digest(folder / "initial.npz") != cache["source"]
    ):
        raise ValueError("Stale volume")
    data = np.load(folder / "prior.npz")
    s, d = lens.fitted()
    n = normals(v, q)
    R, uv, z, seen = visible(s.view, s.cam, v + d, n, triangles(q))
    offset = sample(data["depth"], uv) - z
    radial = np.sqrt(v[:, 0] ** 2 + ((v[:, 1] - nose[1] - 0.019) * 0.58) ** 2)
    trust = (
        seen
        * sample(data["valid"].astype("f"), uv)
        * ramp(0.025, 0.011, abs(offset))
        * ramp(0.090, 0.068, radial)
        * ramp(0.102, 0.133, v[:, 2])
    )
    a, b, D = adjacency(q, len(v))
    area = surface_spacing(D, v)
    radius = 0.0058
    fidelity = area / radius**2 * trust
    reg = area / 0.016**2 + 0.0001
    L = D.T @ D
    mov = linear(
        L + sparse.diags(fidelity + reg), np.clip(offset, -0.013, 0.013) * fidelity
    )
    direction = R[2] - s.cam[6] * (v + d - [0, s.view.height / 2, 0])
    direction /= np.maximum(0.2, direction @ R[2])[:, None]
    return mov[:, None] * direction


def facial_sensors(cams, v, q):
    measurements = []
    for k, item in cams.items():
        s, c = item.fitted()
        strength = dict(front=1.5, rear=0.66, left=0.74, right=0.74).get(k, 1.0)
        srf = Tracked(s, v, q, c, strength, 0.95)
        measurements.append(srf)
    return measurements


def smooth_control(v, q):
    op, quad = catmull(len(v), q)
    return op @ v, quad


def probe(out, v, q, name):
    x, quads = smooth_control(v, q)
    t = triangles(quads)
    frames = [
        render(
            x * 1000,
            t,
            [0, 1583, 55],
            span=290,
            size=(492, 576),
            yaw=a,
            pitch=b,
            light=light,
            up=29,
        )
        for a, b, light in [(0, 1, -33), (-37, 5, 39), (-84, -4, -57), (104, 1, 39)]
    ]
    save(board([frames]), out / (name + ".jpg"), 1610)


def run(label, weight, source="cap", lenses="lenses", levels=0, fuse=True):
    t = time.monotonic()
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    spec = dict(
        weight=weight,
        levels=levels,
        use_maps=fuse,
        source=read(HOME / "lock.json")["fingerprint"],
    )
    data = np.load(HOME / lenses / "initial.npz")
    v, q = data["v"], data["q"]
    cams = reload(v, HOME / lenses)
    raw = np.load(HOME / source / "level0.npz")
    free = motion_region(v, q)
    idx, quad = subset(q, v[:, 1] > v[747, 1] - 0.077, 1)
    if weight:
        movement = prior(v[idx], quad, cams["front"], HOME / lenses, v[294])
        delta = movement * (weight * power(v)[idx, None])
        u, damping = damp_foldovers(
            v[idx], v[idx] + delta, triangles(quad), adjacency(quad, len(idx))[2]
        )
        v[idx] = u
        print(
            "prior",
            np.percentile(delta[:, 2] * 1000, [1, 10, 50, 90, 99]).round(2),
            "mm",
            flush=True,
        )
    spec["coarse"] = check(v, q, cams, "volume")
    probe(out, v, q, "coarse")
    for i in range(levels + 1):
        layer = np.load(HOME / source / f"level{i}.npz")
        if i:
            op, q = catmull(len(v), q)
            rest = op @ v
            free = op @ free
            v = rest + layer["delta"]
        else:
            rest = raw["v"] - raw["delta"]
        idx, quad = subset(q, v[:, 1] > v[747, 1] - 0.077, 1)
        original = v[idx].copy()
        logs = []
        if fuse:
            measures = facial_sensors(cams, original, quad)
            options = dict(
                radius=[0.016, 0.009, 0.005][i],
                retention=[0.14, 0.11, 0.08][i],
                stiff=0.17,
                range_gain=[0.69, 0.34, 0.12][i],
                edge_gain=0.058 / 2**i,
                limit=0.008 / 2**i,
            )
            refined, logs = integrate(
                original,
                quad,
                free[idx],
                measures,
                [7, 4, 3][i],
                options,
                scale=[0.0046, 0.0029, 0.0019][i],
            )
            v[idx] = refined
        before = len(crossings(v[idx], triangles(quad)))
        if before:
            v[idx], trace = relax(v[idx], quad, protected=free[idx] < 0.05)
        minimum = float(ratio(original, v[idx], triangles(quad)).min())
        contact = len(crossings(limit(v[idx], quad), triangles(quad)))
        report = dict(
            minimum=minimum,
            raw=before,
            contact=contact,
            steps=logs,
            seconds=round(time.monotonic() - t, 2),
        )
        print(i, round(minimum, 3), before, contact, report["seconds"], "s", flush=True)
        if i == 0 or i == levels:
            report["metrics"] = check(v, q, cams, f"level{i}")
            probe(out, v, q, f"post{i}")
        spec[f"level{i}"] = report
        np.savez(out / f"level{i}.npz", v=v, q=q, free=free, delta=v - rest)
        write(out / "cranium.json", spec)
    shutil.copyfile(HOME / source / "joints.npz", out / "joints.npz")
    print("seconds", time.monotonic() - t)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--weight", type=float, default=0.0)
    cli.add_argument("--levels", type=int, default=0)
    cli.add_argument("--source", default="cap")
    cli.add_argument("--lenses", default="lenses")
    cli.add_argument("--no-maps", action="store_true")
    args = cli.parse_args()
    run(
        args.label, args.weight, args.source, args.lenses, args.levels, not args.no_maps
    )
