"""Known stop, changing illumination and partial closure at a portrait's sampling pitch."""

import argparse
from time import monotonic
from functools import lru_cache
from collections import Counter
import cv2
import numpy as np
from harness.entrance import Chamber, norm
from glare105 import grid, tile, evidence, OUT, valid, write
from inspection.pupil_anchor import probe
from inspection.records import checksum

STEP = 0.101


@lru_cache(maxsize=36)
def aperture(ang, diameter, step=STEP, precision=4):
    # A small central supersampled patch allows repeated light tests on
    # identical transmitted rays. Offset to roughly centre the exit bundle.
    s = np.sin(np.deg2rad(ang))
    c = np.cos(np.deg2rad(ang))
    view = np.array([s, 0.0, c])
    tangent = np.array([c, 0.0, -s])
    pole = 2.8 * s
    axis = (np.arange(72 * precision) + 0.5 - 36 * precision) * (step / precision)
    x, y = np.meshgrid(axis, axis)
    rays = (x.ravel()[:, None] + pole) * tangent + y.ravel()[:, None] * [0.0, 1.0, 0.0]
    chamber = Chamber()
    result = chamber.trace(rays + view * 25.0, np.broadcast_to(-view, rays.shape))
    good = (
        result.passed
        & (norm(result.point[:, :2]) <= 6.135)
        & (norm(result.iris) < chamber.stop_radius(diameter / 2.0))
    )
    hits = good.reshape(x.shape)
    if not good.any() or max(abs(x[hits]).max(), abs(y[hits]).max()) > 3.4:
        raise ValueError("Check patch bounds")
    center = np.array([x[hits].mean(), y[hits].mean()])
    return (
        hits,
        x - center[0],
        y - center[1],
        center,
        float(good.sum() * (step / precision) ** 2),
    )


def test_case(ang, dia, source, rep, seed, step=STEP, narrow=False):
    rng = np.random.default_rng(seed)
    stop, x, y, offset, area = aperture(ang, dia, step)
    base = rng.uniform(61.0, 139.0)
    noise = rng.uniform(1.0, 4.0)
    blur = rng.uniform(0.058, 0.136)
    # Position and orientation are independent of the recorded portraits.
    center = np.array([137.5, 91.5])
    mid = center + rng.integers(-19, 20, 2)
    truth = mid + offset / step
    phase = rng.uniform(-np.pi, np.pi)
    light = rng.uniform(-0.27, 0.27)
    delta = dia / 2.0
    ux = x * np.cos(light) - y * np.sin(light)
    uy = x * np.sin(light) + y * np.cos(light)
    iris = (
        base
        + 7.0 * np.sin(np.arctan2(y, x) * 22.0 + phase)
        + 5.0 * np.sin(15.0 * np.hypot(x, y))
    )
    iris += 9.0 * np.sin(0.4 * x + 0.8 * y)
    pupil = 9.0 + 1.2 * np.sin(1.3 * x + 0.5 * y)
    gray = np.where(stop, pupil, iris)
    glint = np.zeros(x.shape, bool)
    lid = glint.copy()
    # These are fixtures for the measuring instrument. No claim to lighting realism.
    if source in ("rim", "window", "veil", "mixed", "spot"):
        upper = source in ("window", "veil", "mixed")
        angle = light if upper else phase
        radius = (0.84 if upper else 0.36) * delta * rng.uniform(0.8, 1.08)
        span = 0.88 if upper else (0.12 if source == "spot" else 1.0)
        dx = x + delta * np.sin(angle) * span
        dy = y + delta * np.cos(angle) * span
        glint = ((dx / (0.78 * radius)) ** 2 + (dy / radius) ** 2) < 1.0
        gray[glint] = (
            rng.uniform(98.0, 148.0) if source == "veil" else rng.uniform(209.0, 247.0)
        )
    if source in ("lid", "mixed", "shade"):
        lid = uy > delta * (rng.uniform(0.10, 0.82) - 0.11 * ux**2)
        gray[lid] = (
            rng.uniform(50.0, 110.0) if source == "shade" else rng.uniform(170.0, 211.0)
        )
    w = 72
    chip = cv2.resize(gray, (w, w), interpolation=cv2.INTER_AREA)
    u, v = np.rint(mid - 0.5).astype(int) - (w // 2 - 1)
    raw = np.full((184, 276), base, float)
    raw[v : v + w, u : u + w] = chip
    raw = cv2.GaussianBlur(raw, (0, 0), blur / step)
    raw += rng.normal(0.0, noise, raw.shape)
    rgb = cv2.cvtColor(np.uint8(np.clip(raw, 0.0, 255.0)), cv2.COLOR_GRAY2RGB)
    obs = probe(rgb, step)
    witness = evidence(rgb, step, obs, wide=not narrow)
    r = witness.record
    stats = dict(
        status=r["status"],
        seed=seed,
        kind=source,
        idx=rep,
        angle=ang,
        dia=dia,
        area=area,
        xy=truth.tolist(),
        blocked=float((stop & (glint | lid)).sum() / stop.sum()),
        blur=blur,
        base=base,
        noise=noise,
        result=r,
    )
    for k, item in [
        ("raw", (obs.get("xy"), obs.get("area"))),
        ("inferred", (r.get("registered"), r.get("ellipse", {}).get("area"))),
    ]:
        xy, a = item
        if xy is None:
            continue
        stats[k] = dict(
            xy=xy, area=a, error=float(norm((xy - truth) * step)), bias=(a / area - 1.0)
        )
    return stats, (rgb, obs, witness, step)


def report(rows):
    counts = dict(Counter(r["status"] for r in rows))
    good = [r for r in rows if r["status"] == "consistent"]

    def summary(data, kind):
        if not data:
            return {}
        errors = np.array([[r[kind]["error"], abs(r[kind]["bias"])] for r in data])
        m = np.quantile(errors, [0.5, 0.9, 1.0], axis=0)
        return dict(
            n=len(data),
            xy=m[:, 0].tolist(),
            fraction=m[:, 1].tolist(),
            excessive=int(np.sum((errors[:, 0] > 0.20) | (errors[:, 1] > 0.22))),
        )

    return dict(
        n=len(rows),
        counts=counts,
        raw=summary([r for r in rows if "raw" in r], "raw"),
        paired=summary(good, "raw"),
        recovered=summary(good, "inferred"),
    )


def run(tag, extra=False, repeat=4, narrow=False):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    angles = (19.0, 56.0, 72.0, 84.0) if extra else (0.0, 43.0, 62.0, 76.0)
    diameters = (2.65, 3.8, 4.35) if extra else (2.91, 3.36)
    modes = ("clear", "rim", "spot", "window", "veil", "lid", "shade", "mixed")
    rows = []
    tiles = []
    for i, angle in enumerate(angles):
        for j, dia in enumerate(diameters):
            for k, mode in enumerate(modes):
                for rep in range(repeat):
                    seed = 10**6 * int(extra) + 100000 * i + 10000 * j + 100 * k + rep
                    s, args = test_case(angle, dia, mode, rep, seed, narrow=narrow)
                    rows.append(s)
                    if j == 0 and rep == 0:
                        tiles.append(
                            tile(
                                *args, f"{angle:.0f}°   {mode}    true {s['area']:.2f}"
                            )
                        )
        print(angle, len(rows), flush=True)
    for i in range(0, len(tiles), 16):
        grid(tiles[i : i + 16], 4).save(
            out / f"controls{i}.jpg", quality=96, subsampling=0
        )
    reports = {
        k: report([r for r in rows if k == "any" or r["kind"] == k])
        for k in ("any", *modes)
    }
    write(
        out / "controls.json",
        dict(
            narrow=narrow,
            images=rows,
            reports=reports,
            extra=extra,
            repeat=repeat,
            method=checksum(OUT.parents[1] / "pipeline/inspection/pupil_visibility.py"),
            seconds=round(monotonic() - tick, 2),
        ),
    )
    for k, v in reports.items():
        p = v["recovered"]
        print(
            k,
            v["n"],
            v["raw"].get("n", 0),
            p.get("n", 0),
            p.get("excessive", 0),
            np.round(
                [
                    a
                    for t in ["paired", "recovered"]
                    for a in v[t].get("xy", [])[:2] + v[t].get("fraction", [])[:2]
                ],
                3,
            ),
        )
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--extra", action="store_true")
    cli.add_argument("--repeat", type=int, default=4, choices=range(1, 21))
    cli.add_argument("--narrow", action="store_true")
    run(**vars(cli.parse_args()))
