"""Evaluate alternate closure fields against the same reloaded orbits."""

import argparse
import time
import shutil
import numpy as np
from target import HOME, digest, write, read
from harness.lid_motion import optimize, cage_guard
from harness.elastic import stretches, jacobian
from harness.contact import crossings
from studio import board, save

SIDES = ("Left", "Right")


def submental(v, q, shift, floor):
    """Redistribute shortening in the band joining the chin to the throat."""
    from base import ramp
    from harness.fair import patch
    from harness.elastic import stabilize

    center = v[[783, 787]].mean(0)
    scale = np.ptp(v[:, 1]) / 1.71
    x = (v - center) / (np.array([0.048, 0.032, 0.029]) * scale)
    radius = np.linalg.norm(x, axis=1)
    ids, sub = patch(q, radius < 1.10, 3)
    w = ramp(1.05, 0.51, radius[ids])
    old = v[ids] + shift[ids]
    new, stats = stabilize(old, v[ids], sub, w, floor, pin=0.14, bend=0.24, levels=2)
    if stats.get("max_mm", 0) > 5.0 * scale:
        raise ValueError("Check jaw fit")
    shift[ids] = new - v[ids]
    return stats


def solve(source, label, publish="", guard=0.0, reuse="", throat=0.0, **opts):
    start = time.monotonic()
    out, src = HOME / label, HOME / source
    out.mkdir(exist_ok=True)
    records = dict(
        source=source,
        opts=opts,
        guard=guard,
        throat=throat,
        reuse=reuse,
        hashes={f: digest(src / f) for f in ["level0.npz", "face.npz", "blink.npz"]},
    )
    path = out / "face.npz"
    if path.exists():
        info = read(out / "closure.json")
        if not all(info[k] == v for k, v in records.items()) or info["face"] != digest(
            path
        ):
            raise ValueError("Check closure snapshot")
    else:
        z = np.load(src / "level0.npz")
        eyes = np.load(src / "blink.npz")
        fields = dict(np.load(src / "face.npz"))
        for side in SIDES:
            name = "eyeBlink" + side
            c, r = eyes[side] * 1000.0
            if reuse:
                earlier = read(HOME / reuse / "closure.json")
                file = HOME / reuse / "face.npz"
                if (
                    earlier["hashes"] != records["hashes"]
                    or digest(file) != earlier["face"]
                ):
                    raise ValueError("Check prior blink")
                delta = np.load(file)[name] * 1000.0
                log = earlier[side]
            else:
                delta, log = optimize(
                    z["v"] * 1000,
                    z["q"],
                    fields[name] * 1000,
                    c,
                    r,
                    eyes[side + "rings"],
                    **opts,
                )
            if guard > 0:
                delta, history = cage_guard(
                    z["v"] * 1000,
                    z["q"],
                    fields[name] * 1000,
                    delta,
                    eyes[side + "rings"],
                    margin=guard,
                )
                records["polish" + side] = history
                print(side, history, flush=True)
            fields[name] = delta * 0.001
            records[side] = log
            print(side, log[-1], flush=True)
        if throat > 0:
            records["jaw"] = submental(z["v"], z["q"], fields["jawOpen"], throat)
            print("jaw", records["jaw"], flush=True)
        np.savez(path, **fields)
        write(
            out / "closure.json",
            dict(records, face=digest(path), seconds=time.monotonic() - start),
        )
    if publish:
        dst = HOME / publish
        dst.mkdir()
        shutil.copy2(path, dst / path.name)
        for f in [
            *src.glob("level*.npz"),
            src / "blink.npz",
            src / "oral.npz",
            src / "joints.npz",
        ]:
            shutil.copy2(f, dst / f.name)
        write(dst / "closure.json", read(out / "closure.json"))
        print("materialized", dst)


def oblique(p, t, region, neutral, k=25):
    """Visible globe area in square millimetres from a fan of close cameras."""
    from studio import mat
    from raster import raster

    probe = {}
    for side, sign in zip(SIDES, (1.0, -1.0)):
        center = neutral[
            np.unique(t[(region == 2) & (neutral[t, 0].mean(1) * sign > 0.0)])
        ].mean(0)
        local = np.linalg.norm(neutral - center, axis=1) < 32
        keep = local[t].any(1)
        f = t[keep]
        r = region[keep]
        probe[side] = []
        for yaw, pitch in [
            (0, 0),
            (-38, 0),
            (32, 0),
            (0, 17),
            (0, -17),
            (-25, 15),
            (-25, -15),
        ]:
            w, h = 36 * k, 22 * k
            pos = (p - center) @ mat(yaw * sign, pitch).T
            screen = pos * [k, -k, 1.0] + [(w - 1) / 2, (h - 1) / 2, 0.0]
            hit, bar, z = raster(screen, f, w, h)
            mask = (hit >= 0) & np.isin(r[hit], [1, 2, 3])
            probe[side].append(
                dict(yaw=yaw, pitch=pitch, area=float(mask.sum() / k**2))
            )
    return probe


def review(master, labels, level, phases, tag="lids"):

    from perform import change, setup, openings
    from inspect_master import render
    from master import write_coords, axes

    keys, rig, v, t, r = setup(HOME / master, level)
    initial = np.empty((len(keys[0].data), 3), "f")
    keys[0].data.foreach_get("co", initial.ravel())
    centre = v[np.unique(t[(r == 2) & (v[t, 0].mean(1) > 0)])].mean(0)
    tri = (abs(v[t, 1].mean(1) - centre[1]) < 35) & (v[t, 2].mean(1) > centre[2] - 49)
    tri &= abs(v[t, 0].mean(1)) < 70
    ids, inv = np.unique(t[tri], return_inverse=True)
    f = inv.reshape(-1, 3)
    reg = r[tri]
    skin = f[reg == 0]
    J, a = jacobian(v[ids].astype(float), skin)
    report = {}
    for label in labels:
        out = HOME / label
        z = np.load(out / "face.npz")
        for side in SIDES:
            key = "eyeBlink" + side
            write_coords(keys[key].data, initial + axes(z[key]))
        keys[0].id_data.update_tag()
        states = []
        data = []
        viewable = [0.0, 0.5, 1.0]
        for frac in np.linspace(0, 1, phases):
            points = change(keys, {"eyeBlink" + side: frac for side in SIDES})[ids]
            pair = crossings(points * 0.001, f)
            lo, hi, *_ = stretches(J @ points)
            ap = openings(points, f, reg, v[ids])[:4]
            data.append(
                dict(
                    fraction=frac,
                    pairs=len(pair),
                    opening=ap,
                    ratio=np.percentile(lo, [0, 0.1, 1]).tolist()
                    + np.percentile(hi, [99, 99.9, 100]).tolist(),
                )
            )
            if frac == 1:
                data[-1]["oblique"] = oblique(points, f, reg, v[ids])
            if frac in viewable:
                states.append(
                    render(
                        points,
                        f,
                        reg,
                        centre,
                        span=32,
                        size=(650, 439),
                        yaw=0,
                        pitch=0,
                        light=-47,
                    )
                )
            if frac == 1:
                states.append(
                    render(
                        points,
                        f,
                        reg,
                        centre,
                        span=32,
                        size=(650, 439),
                        yaw=-47,
                        pitch=8,
                        light=58,
                    )
                )
                print(
                    label,
                    level,
                    [n["pairs"] for n in data],
                    ap,
                    np.round(data[-1]["ratio"], 3),
                    flush=True,
                )
        report[label] = data
        save(
            board([states], ["Neutral", "Half", "Closed", "Oblique"]),
            out / f"{tag}{level}.jpg",
            2450,
        )
        write(out / f"{tag}{level}.json", dict(master=master, level=level, states=data))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", default="lids")
    cli.add_argument("--source", default="indicated")
    cli.add_argument("--throat", type=float, default=0.0)
    cli.add_argument("--guard", type=float, default=0.0)
    cli.add_argument("--reuse", default="")
    cli.add_argument("--publish", default="")
    cli.add_argument("--master", default="shell4")
    cli.add_argument("--label")
    cli.add_argument("--review", nargs="+")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--phases", type=int, default=7)
    for k, d in [
        ("raise_mm", 1.6),
        ("floor", 0.47),
        ("ceiling", 1.71),
        ("pin", 0.10),
        ("edge", 0.45),
        ("match", 3.0),
        ("margin", 0.27),
        ("contact", 0.05),
        ("hardness", 140.0),
        ("rounds", 3),
        ("steps", 87),
        ("dense", 0.0),
        ("fan", 0.0),
        ("envelope", 0.0),
        ("spread", 0.0),
        ("slip", 0.0),
        ("turn", 1.0),
        ("overlap", 0.0),
        ("seal", 1.0),
        ("arc", 0.0),
    ]:
        cli.add_argument("--" + k, type=type(d), default=d)
    a = vars(cli.parse_args())
    reviewargs = [a.pop(k) for k in ("master", "review", "level", "phases", "tag")]
    if a["label"]:
        solve(**a)
    if reviewargs[1]:
        review(*reviewargs)
