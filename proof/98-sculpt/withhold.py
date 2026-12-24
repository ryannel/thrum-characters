"""What does the generated volume predict where the maps cannot see?

New camera subsets each get a fresh articulated fit. Evaluate withheld directions
with one shared calibration per subset. Never accept the four final check angles here.
"""

import argparse
import time
import numpy as np
from bind import TurnFit, rig, cameras
from target import SUBJECT, HOME, FIT, digest, write, read
from continuous import broad_only, coverage
from volume import align, support
from prior import generated
from relief import instrument, integrate, confidence, metrics
from harness.surface import body_quads, unpinch, adjacency, surface_spacing, fuse, ratio
from harness.contact import relax, crossings
from base import triangles, normals, ramp, catmull
from multires import limit
from studio import save, render, board


def split(train):
    if (
        not set(train).issubset(FIT)
        or len(set(train)) != len(train)
        or "front" not in train
        or len(train) == len(FIT)
    ):
        raise ValueError(
            "Choose a strict subset of the development views including the front"
        )
    return [k for k in FIT if k not in train]


def start(train):
    split(train)
    model = TurnFit(rig(), cameras(train))
    seed, _ = model.solve("pose", steps=16)
    x, _ = model.solve("shape", initial=seed, steps=26)
    q = body_quads()
    obs = instrument(model, x)
    v = unpinch(model.stance(x))
    free = confidence(v, model.space.skin, model.space.bones)
    veto = coverage(v, q, obs)
    v = broad_only(v, q, veto)
    free *= 1 - 0.92 * ramp(0.15, 0.84, veto) * ramp(
        0.016, 0.006, np.sqrt(surface_spacing(adjacency(q, len(v))[2], v))
    )
    v, _ = relax(v, q)
    return model, x, obs, v, q, free


def calibrate(model, x, v):
    # All variants use these cameras and the identical posed shape coefficients.
    taken = {o.name for o in model.views}
    trial = TurnFit(model.space, cameras([k for k in FIT if k not in taken]))
    init = trial.mean.copy()
    init[: trial.k] = x[: model.k]
    y, _ = trial.solve("camera", initial=init, steps=24, vertices=v)
    if not np.allclose(init[: trial.k], y[: trial.k], atol=1.0e-9, rtol=0.0):
        raise ValueError("Withheld camera changed the subject")
    return trial, y, instrument(trial, y)


def controls(sensors, v, q):
    f = triangles(q)
    n = normals(v, q)
    signals = [s.scatter(v, n, f) for s in sensors]
    _, g, _, z = fuse(signals, n)
    return ramp(0.82, 0.09, np.maximum(g, z))


def generate_hint(v, q, free, resolution):
    raw, f = generated("body", resolution)
    model, sn, info = align(raw, f, v, q)
    d, w, area = support(v, q, model, sn, free)
    return d, w, area, info


def bank(out, views):
    t0 = time.monotonic()
    model, x, obs, v, q, free = start(views)
    print("fit", views, round(time.monotonic() - t0, 2), flush=True)
    tag = controls(obs, v, q)
    arrays = {}
    meta = dict(
        views=list(views), source=read(HOME / "lock.json")["fingerprint"], mesh={}
    )
    for resolution in (512, 1024):
        k = str(resolution)
        d, w, area, rec = generate_hint(v, q, free, resolution)
        arrays["gap" + k] = d
        arrays["conf" + k] = w
        mesh = HOME / "solid" / ("body" + k) / "oriented.npz"
        meta["mesh"][k] = dict(sha256=digest(mesh), fit=rec)
        print(
            k,
            np.round(np.percentile(d * 1000, [10, 50, 90]), 2),
            "mm",
            round(time.monotonic() - t0, 2),
            flush=True,
        )
    hold, y, _ = calibrate(model, x, v)
    meta["test"] = [s.name for s in hold.views]
    np.savez(
        out / "frozen.npz",
        v=v,
        q=q,
        free=free,
        area=area,
        missing=tag,
        x=x,
        y=y,
        **arrays,
    )
    meta["artifact"] = digest(out / "frozen.npz")
    meta["seconds"] = time.monotonic() - t0
    write(out / "input.json", meta)


def read_bank(out):
    meta = read(out / "input.json")
    if split(meta["views"]) != meta["test"]:
        raise ValueError("Camera partition changed")
    if meta["source"] != read(HOME / "lock.json")["fingerprint"] or meta[
        "artifact"
    ] != digest(out / "frozen.npz"):
        raise ValueError("Stale camera subset")
    for k, item in meta["mesh"].items():
        if item["sha256"] != digest(HOME / "solid" / ("body" + k) / "oriented.npz"):
            raise ValueError("Stale model")
    z = dict(np.load(out / "frozen.npz"))
    s = rig()
    model = TurnFit(s, cameras(meta["views"]))
    trial = TurnFit(s, cameras(meta["test"]))
    return z, instrument(model, z["x"]), instrument(trial, z["y"])


def mixture(z, key):
    a, b, w, u = [z[k] for k in ("gap512", "gap1024", "conf512", "conf1024")]
    mass = w + u
    if key == "small":
        return a, w
    if key == "large":
        return b, u
    if key == "both":
        return (a * w + b * u) / np.maximum(0.001, mass), 0.5 * mass
    if key == "agree":
        conf = np.sqrt(w * u) * ramp(0.013, 0.003, abs(a - b))
        return 0.5 * (a + b), conf
    raise ValueError("Check prior")


def summary(details):
    return (
        np.mean(
            [
                [a["iou"], a["normal_deg"][1], a["core_deg"][1]]
                for a in details.values()
            ],
            axis=0,
        )
        .round(5)
        .tolist()
    )


def show(v, q, frame):
    op, quad = catmull(len(v), q)
    return render(
        (op @ v) * 1000,
        triangles(quad),
        [0, 855, 39],
        span=1815,
        size=(381, 643),
        yaw=frame[0],
        pitch=frame[1],
        light=frame[2],
    )


def test(v, q, train, check):
    fit = metrics(v, q, train)
    missing = metrics(v, q, check)
    return dict(
        fitted=fit, omitted=missing, training=summary(fit), testing=summary(missing)
    )


def run(
    label,
    views=None,
    methods=("maps", "small", "large", "both", "agree"),
    strength=1.35,
    full=False,
    tag="trial",
):
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    if views is not None:
        bank(out, views)
    started = time.monotonic()
    z, obs, hold = read_bank(out)
    v, q, free = [z[k] for k in ("v", "q", "free")]
    report = dict(
        subset=digest(out / "input.json"), strength=strength, full=full, methods={}
    )
    samples = []
    for name in methods:
        prior = None
        entry = {}
        if name != "maps":
            gap, w = mixture(z, name)
            if not full:
                w = w * z["missing"]
            prior = (gap, strength * w * z["area"] / 0.028**2)
            entry["supported_area"] = float(w @ z["area"] / z["area"].sum())
        y, _ = integrate(v, q, free, obs, 6, dict(range_gain=0.28), prior=prior)
        y, history = relax(y, q, limit=5)
        entry.update(test(y, q, obs, hold))
        entry["crossings"] = history
        entry["limit_contacts"] = int(len(crossings(limit(y, q), triangles(q))))
        entry["area_ratio"] = float(ratio(v, y, triangles(q)).min())
        np.savez(out / (tag + "-" + name + ".npz"), v=y, q=q, delta=y - v)
        print(
            name,
            entry["training"],
            entry["testing"],
            "contacts",
            history[-1],
            entry["limit_contacts"],
            flush=True,
        )
        report["methods"][name] = entry
        samples.append(y)
    rows = [
        [show(y, q, frame) for y in samples]
        for frame in [(38, -7, -51), (-89, 3, 56), (158, 4, -35)]
    ]
    save(
        board(
            rows,
            list(methods),
            title=f"{SUBJECT.title}           •       Available to fit     /     "
            + "   ".join(o.view.name for o in obs),
        ),
        out / (tag + ".jpg"),
        2000,
    )
    report["seconds"] = time.monotonic() - started
    write(out / (tag + ".json"), report)
    print("time", report["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--views", nargs="+", choices=FIT)
    cli.add_argument(
        "--methods", nargs="+", default=["maps", "small", "large", "both", "agree"]
    )
    cli.add_argument("--strength", type=float, default=1.35)
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--tag", default="trial")
    run(**vars(cli.parse_args()))
