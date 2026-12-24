"""Test the two Blender Studio public guides as local relief on E."""

import argparse
import time
import numpy as np
from target import SUBJECT, HOME, digest, read, write
from base import triangles, normals, ramp
from harness.surface import ratio, dot
from harness.anatomical import flow
from harness.contact import crossings
from harness.elastic import all_halves
from harness.pads import perimeter
from harness.fair import metric
from anatomical_bank import REGIONS
from anatomical_evidence import assess, reload
from multires import limit
from studio import save, render, board


def gallery(variants, q):
    f = triangles(q)
    result = []
    for a, h, lamp, centre, span in [
        (-15, 5, -58, [0, 477, 0], 345),
        (-148, 3, 68, [0, 494, 0], 341),
        (-33, -1, 62, [0, 180, 13], 319),
        (-119, 2, -52, [249, 1099, 32], 254),
        (-29, -4, 69, [4, 1421, 5], 371),
        (153, 1, 71, [0, 1325, 28], 433),
    ]:
        result.append(
            [
                render(
                    v * 1000,
                    f,
                    centre,
                    size=(635, 517),
                    span=span,
                    yaw=a,
                    pitch=h,
                    light=lamp,
                )
                for v in variants
            ]
        )
    return result


def bank_data(label):
    src = HOME / label
    meta = read(src / "anatomy.json")
    level = meta["level"]
    base = HOME / meta["source"] / f"level{level}.npz"
    if (
        meta["fingerprint"] != read(HOME / "lock.json")["fingerprint"]
        or digest(base) != meta["parent"]
        or digest(src / "regions.npz") != meta["sha256"]
    ):
        raise ValueError("Check prior source")
    for name, row in meta["guides"].items():
        if row["artifact"] != digest(src / (name + ".npz")):
            raise ValueError("Changed prior")
    return meta, dict(np.load(base)), dict(np.load(src / "regions.npz"))


def options(src, basis, width, denoise, cap):
    cols = basis["area"]
    d = {}
    for name in ("female", "male"):
        data = np.load(src / (name + ".npz"))
        d[name] = flow(
            basis["v"],
            basis["q"],
            data["offset"],
            data["conf"],
            np.ones(len(cols)),
            width * 0.001,
            denoise * 0.001,
            cap,
        )
        yield name, d[name] * cols.sum(1)
    g, h = d["female"], d["male"]
    yield "mean", 0.5 * (g + h) * cols.sum(1)
    yield "agree", 0.5 * (g + h) * cols.sum(1) * ramp(0.0016, 0.00015, abs(g - h))


def audit(out, info, layer, basis, variants, exposure):
    obs = reload(exposure, info["parent"], basis["idx"])
    raw, q = layer["v"], layer["q"]
    v = limit(raw, q)
    idx, sub = basis["idx"], basis["q"]
    n = normals(v, q)[idx]
    f = triangles(sub)
    both = all_halves(sub)
    windows = basis["area"].copy()
    _, mass = metric(v[idx], sub)
    windows = windows * mass[:, None] * 1.0e6
    pictures = [v]
    labels = ["Incoming"]
    for name, offset in variants:
        candidate = raw.copy()
        delta = offset[:, None] * n
        if np.max(abs(delta[perimeter(sub)]), initial=0) > 1.0e-11:
            raise ValueError("Motion on patch boundary")
        candidate[idx] += delta
        y = limit(candidate, q)
        labels.append(name)
        pictures.append(y)
        contacts = [len(crossings(mesh[idx], f)) for mesh in (candidate, y)]
        minimum = float(
            min(
                ratio(x[idx], w[idx], both).min() for x, w in [(raw, candidate), (v, y)]
            )
        )
        if any(contacts) or minimum < 0.35:
            raise ValueError(("Contact or area limit", name, contacts, minimum))
        motion = dot(y[idx] - v[idx], n)
        evaluation = assess(n, normals(y, q)[idx], motion, windows, obs)
        stats = []
        for i, k in enumerate(REGIONS):
            use = basis["area"][:, i] > 0.3
            stats.append(
                np.percentile(abs(motion[use]) * 1000, [50, 90, 99, 100])
                .round(4)
                .tolist()
            )
        file = out / (name + ".npz")
        np.savez(file, idx=idx, q=sub, delta=delta)
        info["variants"][name] = dict(
            sha256=digest(file),
            contacts=contacts,
            minimum_area=minimum,
            mm=stats,
            evidence=evaluation,
        )
        print(name, round(minimum, 3), [r[1] for r in stats], flush=True)
    save(
        board(
            gallery(pictures, q),
            labels,
            title=f"{SUBJECT.title}          •       Local differential transfer    /    unchanged rig",
        ),
        out / "registration.jpg",
        2850,
    )


def run(
    label,
    bank="public2",
    exposure="litinput",
    width=10.0,
    denoise=2.4,
    cap=2.2,
    scale=1.0,
):
    started = time.monotonic()
    out, src = HOME / label, HOME / bank
    if out == src:
        raise ValueError("Use a new label")
    out.mkdir(exist_ok=True, parents=True)
    meta, layer, basis = bank_data(bank)
    info = {k: meta[k] for k in ("parent", "fingerprint", "source", "level", "regions")}
    info.update(
        bank=bank,
        correspondence=digest(src / "anatomy.json"),
        width=width,
        denoise=denoise,
        cap=cap,
        scale=scale,
        variants={},
    )
    values = [(k, d * scale) for k, d in options(src, basis, width, denoise, cap)]
    audit(out, info, layer, basis, values, exposure)
    info["seconds"] = time.monotonic() - started
    write(out / "trial.json", info)
    print("seconds", info["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--bank", default="public2")
    cli.add_argument("--exposure", default="litinput")
    cli.add_argument("--width", type=float, default=10.0)
    cli.add_argument("--denoise", type=float, default=2.4)
    cli.add_argument("--cap", type=float, default=2.2)
    cli.add_argument("--scale", type=float, default=1.0)
    run(**vars(cli.parse_args()))
