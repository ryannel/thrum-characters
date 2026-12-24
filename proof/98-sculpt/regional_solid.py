"""Test canonicalized local TRELLIS.2 predictions with whole-character geometry fixed."""

import argparse
import time
import numpy as np
from scipy.spatial.transform import Rotation
from base import triangles, ramp
from target import HOME, digest, write, read
from solid import LOWER
from prior import generated
from studio import save, render, board
from volume import align
from harness.fair import patch
from harness.anatomical import correspond, flow, contrast
from harness.radiance import LightRelief
from anatomical_evidence import reload
from anatomical_blend import compare
from anatomical_trial import bank_data, audit, options


def heading(v):
    h = (v[:, 1] - v[:, 1].min()) / np.ptp(v[:, 1])
    ankle = v[(h > 0.15) & (h < 0.21)]
    toes = v[h < 0.065]
    if min(len(ankle), len(toes)) < 15:
        raise ValueError("Check feet")
    delta = (toes.mean(0) - ankle.mean(0))[[0, 2]]
    if np.linalg.norm(delta) < 0.035 * np.ptp(v[:, 1]):
        raise ValueError("Uncertain foot heading")
    return float(np.degrees(np.arctan2(*delta)))


def bank(label, source="public2", size=512, views=tuple(LOWER)):
    start = time.monotonic()
    out = HOME / label
    out.mkdir(exist_ok=False)
    meta, layer, basis = bank_data(source)
    raw = np.load(HOME / meta["source"] / "level0.npz")
    j, q0 = patch(raw["q"], raw["v"][:, 1] < 0.688, rings=0)
    ref = raw["v"][j]
    mv, q = basis["v"], basis["q"]
    selection = mv[:, 1] < 0.75
    i, t = patch(q, selection, rings=0)
    use = basis["area"][:, :3].sum(1) > 0
    if np.any(~selection & use):
        raise ValueError("Insufficient surface")
    positions = mv[i]
    gallery = [(ref, triangles(q0))]
    data = dict(
        public=source,
        public_sha=digest(HOME / source / "anatomy.json"),
        size=size,
        entries={},
    )
    for key in views:
        view = LOWER[key]
        src = HOME / "solid" / (key + str(size))
        points, faces = generated(key, size)
        yaw = heading(points)
        v = points @ Rotation.from_euler("y", yaw, degrees=True).as_matrix()
        solid, sn, fit = align(v, faces, ref, q0)
        gallery.append((solid, faces))
        result = correspond(
            positions,
            t,
            positions,
            solid,
            sn,
            widths=(0.066, 0.038, 0.023),
            steps=5,
            pre=0.025,
        )
        gap = np.zeros(len(mv))
        conf = gap.copy()
        gap[i] = result.gap
        conf[i] = result.confidence
        file = out / (key + ".npz")
        np.savez(file, offset=gap, conf=conf)
        data["entries"][key] = dict(
            view=view,
            yaw=yaw,
            aligned=fit,
            trace=result.log,
            observation=digest(src / "input.png"),
            mesh=digest(src / "oriented.npz"),
            artifact=digest(file),
            supported=float(np.mean(conf[use] > 0.35)),
        )
        print(
            key,
            round(yaw, 3),
            fit["mean_mm"][-1],
            data["entries"][key]["supported"],
            flush=True,
        )
    data["seconds"] = time.monotonic() - start
    write(out / "lower.json", data)
    rows = []
    for lon, lat, sun in [(0, 0, -45), (-57, 4, 43), (161, -5, -54)]:
        rows.append(
            [
                render(
                    p * 1000,
                    f,
                    [0, 342, 36],
                    span=769,
                    size=(449, 800),
                    yaw=lon,
                    pitch=lat,
                    light=sun,
                )
                for p, f in gallery
            ]
        )
    save(
        board(
            rows,
            ["E cage"] + [LOWER[k] for k in views],
            "TRELLIS.2   /   independent predictions in anatomical space",
        ),
        out / "registration.jpg",
        2000,
    )
    print("seconds", time.monotonic() - start)


def challenge(
    label, solids, exposure="litinput", width=18.0, denoise=2.8, cap=2.6, guard=True
):
    start = time.monotonic()
    out = HOME / label
    src = HOME / solids
    out.mkdir(exist_ok=False)
    meta = read(src / "lower.json")
    public = HOME / meta["public"]
    if digest(public / "anatomy.json") != meta["public_sha"]:
        raise ValueError("Check parent")
    m, layer, basis = bank_data(meta["public"])
    obs = reload(exposure, m["parent"], basis["idx"])
    v, q = basis["v"], basis["q"]
    lower = basis["area"][:, :3].sum(1)
    weights = basis["area"].sum(1)
    fields = []
    for key in meta["entries"]:
        file = src / (key + ".npz")
        if digest(file) != meta["entries"][key]["artifact"]:
            raise ValueError("Changed prior")
        z = np.load(file)
        dd = flow(
            v, q, z["offset"], z["conf"], lower, width * 0.001, denoise * 0.001, cap
        )
        fields.append((key, dd))
    logs = {k: m[k] for k in ("parent", "fingerprint", "source", "level", "regions")}
    logs.update(
        bank=solids,
        correspondence=digest(src / "lower.json"),
        width=width,
        denoise=denoise,
        cap=cap,
        guard=guard,
        light=digest(HOME / exposure / "exposure.json"),
        variants={},
        prediction={},
    )
    model = LightRelief(v, q)
    a = dict(options(public, basis, 18.0, 2.4, 2.2))
    original = [
        contrast(v, q, weights, 0.01, 0.0025, 0.0018),
        contrast(v, q, weights, 0.005, 0.0015, 0.0009),
        a["female"],
        a["male"],
    ]
    solid = [w for name, w in fields]
    cases = fields.copy()
    for name, p in (
        ("current", original),
        ("local", solid),
        ("together", original + solid),
    ):
        tags = ([None] * len(original) if name != "local" else []) + (
            [LOWER[k] for k, _ in fields] if name != "current" else []
        )
        delta, info = compare(
            model,
            obs,
            p,
            basis,
            58.0,
            26.0,
            0.008,
            0.17,
            1.2,
            1.65,
            conditions=tags if guard else (),
        )
        logs["prediction"][name] = info
        err = np.array(info["limit_error"])
        gain = np.array(info["amplitudes"])[err.argmin(1)] * ramp(
            0.998, 0.980, err.min(1)
        )
        alpha = basis["area"] @ gain / np.maximum(0.05, weights)
        cases.append((name, 0.00155 * np.tanh(delta * alpha / 0.00155)))
        print(name, err.min(1)[:3], flush=True)
    audit(out, logs, layer, basis, cases, exposure)
    logs["seconds"] = time.monotonic() - start
    write(out / "trial.json", logs)
    print("seconds", logs["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--solids")
    cli.add_argument("--views", nargs="+", choices=list(LOWER), default=list(LOWER))
    cli.add_argument("--light-only", action="store_true")
    cli.add_argument("--size", type=int, default=512)
    cli.add_argument("--width", type=float, default=18.0)
    cli.add_argument("--denoise", type=float, default=2.8)
    cli.add_argument("--cap", type=float, default=2.6)
    a = cli.parse_args()
    if a.solids:
        challenge(
            a.label,
            a.solids,
            width=a.width,
            denoise=a.denoise,
            cap=a.cap,
            guard=not a.light_only,
        )
    else:
        bank(a.label, size=a.size, views=a.views)
