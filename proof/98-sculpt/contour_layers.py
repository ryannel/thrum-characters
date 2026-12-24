"""Camera-balanced body refinement on a single multiresolution surface."""

from dataclasses import dataclass
import argparse
import time
import numpy as np
from target import read, HOME, FIT, digest, write
from tiles import boxes, fields, SHAPE, CORE
from tile_check import reference
from bind import load
from relief import instrument
from sculpt_layers import inherit, slice_data, source_size, stats
from harness.patch import crop_transform
from harness.relieffit import gradients
from harness.surface import visible, ratio, dot, adjacency
from harness.elastic import all_halves
from harness.contact import crossings
from harness.tiles import SensorSum, add_tile, norm_fit, residual
from base import unit, normals, triangles
from raster import sample


def sampling(s, v, q, n, a, b, power):
    data = s.fields
    r, uv, z, w = visible(s.view, s.cam, v, n, triangles(q))
    u = (uv[a] + uv[b]) * 0.5
    normal = unit(sample(data["normal"], u))
    ref = unit(n[a] + n[b]) @ r.T
    valid = sample(data["valid"].astype("f"), u) * np.sqrt(w[a] * w[b])
    cov = sample(data["exclude"].astype("f"), u)
    weight = norm_fit(normal, ref, ref[:, 2], valid, power) * (1 - cov)
    return r, u, normal, weight


def active_tiles(s, screen, bank, parts, radius):
    name = s.view.name
    size = source_size(bank, name)
    regs = boxes(s.fields, size)
    field = SensorSum.empty(len(screen))
    for part in parts:
        box = regs[part]
        centre, pitch = crop_transform(s.view, box, size, SHAPE[::-1])
        uv = s.view.metric(screen) / [pitch, -pitch] + centre
        broad, ok, _, _ = reference(s.fields, box, size)
        a, b = [
            unit(fields(bank, "normal", name, box, part, i)) for i in ("raw", "flip")
        ]
        change, trust = residual(broad, a, b, ok, pitch, radius)
        add_tile(field, uv, change, trust)
    return field


@dataclass
class Slopes:
    normal: np.ndarray
    weight: np.ndarray

    def project(self, v, n, q, mid):
        if len(self.weight) != len(mid[0]):
            raise ValueError("Stale edge order")
        return self.normal, self.weight


def observe(sensors, v, q, power, parts, radius, cache):
    n = normals(v, q)
    a, b, _ = adjacency(q, len(v))
    bank = read(HOME / "lock.json")
    out = {}
    for s in sensors:
        key = s.view.name
        path = cache / (key + ".npz")
        r, uv, broad, weight = sampling(s, v, q, n, a, b, power)
        if parts:
            obs = active_tiles(s, uv, bank, parts, radius)
            target = obs.transfer(broad, 1.0)
            strength = obs.strongest
        else:
            target = broad
            strength = np.zeros_like(weight)
        valid = weight > 0.12
        out[key] = dict(
            count=int(valid.sum()),
            trust=stats(strength[valid]),
            change_degrees=stats(
                np.degrees(np.arccos(np.clip(dot(target, broad), -1, 1)))[valid]
            ),
        )
        print(key, out[key], flush=True)
        np.savez(
            path,
            weight=weight.astype("f"),
            broad=(broad @ r).astype("f"),
            local=(target @ r).astype("f"),
        )
    return out


def combine(cache, views, weight):
    observations = []
    for name in views:
        with np.load(cache / (name + ".npz")) as data:
            blend = unit(data["broad"] * (1 - weight) + data["local"] * weight)
            observations.append(Slopes(blend, data["weight"]))
    return observations


def run(
    source,
    label,
    views,
    parts,
    level,
    cache,
    reuse,
    power,
    trend,
    radius,
    weight,
    scale,
    membrane,
    bend,
    cap,
    strain=0.0,
):
    start = time.monotonic()
    report = dict(options=locals().copy())
    fit, p = load()
    src = HOME / source
    dest = HOME / label
    if src == dest:
        raise ValueError("Separate destination required")
    dest.mkdir(exist_ok=True, parents=True)
    cache = HOME / "slopes" / (cache or label)
    cache.mkdir(exist_ok=True, parents=True)
    v, idx, q, free, layers = slice_data(src, level, fit.space)
    print("local vertices", len(v), "active", int(np.sum(free > 0.001)), flush=True)
    sensors = [s for s in instrument(fit, p) if s.view.name in views]
    signature = dict(
        digest=digest(src / f"level{level}.npz"),
        power=power,
        radius=trend,
        parts=list(parts),
        views=list(views),
        vertices=len(idx),
        revision=1,
    )
    if reuse:
        meta = read(cache / "observations.json")
        if meta["source"] != signature or any(
            digest(cache / (k + ".npz")) != meta["sha"][k] for k in views
        ):
            raise ValueError("Stale gradient cache")
    else:
        metrics = observe(sensors, v, q, power, parts, trend * 0.001, cache)
        meta = dict(
            source=signature,
            stats=metrics,
            sha={k: digest(cache / (k + ".npz")) for k in views},
        )
        write(cache / "observations.json", meta)
    report["signals"] = meta
    samples = combine(cache, views, weight)
    field = gradients(v, q, samples)
    motion = field.solve(free, radius * 0.001, membrane, bend, scale, cap * 0.001)
    if strain:
        from harness.relieffit import bounded_relief

        motion, report["strain"] = bounded_relief(v, q, motion, strain)
    d = np.linalg.norm(motion, axis=1) * 1e3
    r = ratio(v, v + motion, all_halves(q))
    count = len(crossings(v + motion, triangles(q)))
    report.update(
        delta_mm=stats(d[free > 0.01]), min_area=float(r.min()), contacts=int(count)
    )
    if r.min() < 0.43 or count > 0:
        write(dest / "reject.json", report)
        raise ValueError((r.min(), count))
    delta = np.zeros_like(layers[-1]["v"])
    delta[idx] = motion
    report["last_level"] = inherit(src, dest, level, layers[-1], delta)
    report["seconds"] = time.monotonic() - start
    print(
        report["delta_mm"],
        round(r.min(), 3),
        count,
        "seconds",
        round(report["seconds"], 2),
        flush=True,
    )
    write(dest / "transfer.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="planes")
    cli.add_argument("--label", required=True)
    cli.add_argument("--views", nargs="+", default=FIT, choices=FIT)
    cli.add_argument("--parts", nargs="*", default=CORE)
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--cache")
    cli.add_argument("--reuse", action="store_true")
    for key, value in dict(
        power=3.0,
        trend=16.0,
        radius=8.0,
        weight=1.0,
        scale=1.42,
        membrane=0.037,
        bend=0.005,
        cap=2.8,
        strain=0.0,
    ).items():
        cli.add_argument("--" + key, type=float, default=value)
    run(**vars(cli.parse_args()))
