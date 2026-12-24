"""Cross-camera, high-pass shape-from-shading experiment on the connected skin."""

import argparse
import time
from PIL import Image
import numpy as np
import cv2
from target import SUBJECT, read, HOME, FIT, digest, write
from tiles import make_frame
from studio import save, board
from bind import load
from relief import instrument
from sculpt_layers import inherit, slice_data, stats
from anatomy_review import camera, draw
from hinges import affected, display
from harness.patch import subset
from harness.tiles import average
from harness.radiance import Shade, LightRelief, basis, derivative, fit_light
from harness.surface import visible, ratio, dot
from harness.elastic import all_halves
from harness.contact import crossings
from base import unit, ramp, normals, triangles
from raster import sample


def maps(s, bank, v, n, q, short, long, factor=2):
    original, _ = make_frame(s.view.name, bank)
    size = tuple(int(i * factor) for i in s.view.size)
    lens = camera(s.view, [0, 0, *original.size], original.size, size[::-1])
    rgb = np.array(original.resize(size, Image.Resampling.LANCZOS))
    del original
    color = np.log(np.maximum(17, rgb.astype("f")))
    y = color @ np.array([0.58, 0.35, 0.07], "f")
    tint = color[:, :, 0] - color[:, :, 1]
    del color

    def resize(a):
        return cv2.resize(a.astype("f"), size, interpolation=cv2.INTER_LINEAR)

    broad = unit(resize(s.fields["normal"]))
    ok = (
        (resize(s.fields["valid"]) > 0.97)
        & (resize(s.fields["exclude"]) < 0.001)
        & (broad[:, :, 2] > 0.24)
    )
    ok[: int(0.182 * size[1])] = False
    ok[int(0.921 * size[1]) :] = False
    f = triangles(q)
    hit, _, _, measure, _ = draw((v, f, n), lens, s.cam)
    ok &= (hit >= 0) & (measure[:, :, 2] > 0.21) & (dot(measure, broad) > 0.78)
    distance = cv2.distanceTransform(ok.astype("u1"), cv2.DIST_L2, 5) * lens.pitch
    confident = ok * ramp(0.002, 0.009, distance)
    c, mae = fit_light(measure, y, confident)
    # Restrict illumination fitting to exposed, front-facing skin.
    z = basis(measure[ok]) @ c.astype("f")
    residual = np.zeros_like(y)
    residual[ok] = y[ok] - z
    lo = short * 0.001 / lens.pitch
    hi = long * 0.001 / lens.pitch
    a = average(residual, confident, lo)
    b = average(residual, confident, hi)
    delta = a - b
    chroma = average(tint, confident, lo) - average(tint, confident, hi)
    R, uv, _, vis = visible(lens, s.cam, v, n, f)
    normal = n @ R.T
    valid = sample(confident, uv) * vis
    # A chromatic line is less likely to be a geometric wrinkle.
    valid *= ramp(0.041, 0.011, abs(sample(chroma, uv)))
    valid *= ramp(0.151, 0.073, abs(sample(delta, uv)))
    amp = sample(delta, uv)
    active = valid > 0.41
    sig = derivative(normal, c) @ R
    record = dict(
        derivative=sig.astype("f"),
        residual=amp.astype("f"),
        confidence=valid.astype("f"),
        facing=normal[:, 2].astype("f"),
    )
    info = dict(
        light=np.round(c, 6).tolist(),
        error=mae,
        contrast=stats(abs(amp[active])),
        strength=stats(np.linalg.norm(sig[active], axis=1)),
    )
    thumbnail = Image.fromarray(
        np.where(
            (confident > 0.17)[:, :, None],
            np.clip(147 + delta[:, :, None] * 1180, 0, 255),
            np.array([38, 48, 54]),
        ).astype("u1")
    ).resize((382, 573), Image.Resampling.LANCZOS)
    return record, info, thumbnail


def capture(cache, src, sensors, v, q, idx, short, long, level, reuse):
    bank = read(HOME / "lock.json")
    cache.mkdir(exist_ok=True, parents=True)
    spec = dict(
        mesh=digest(src / f"level{level}.npz"),
        source=bank["fingerprint"],
        short=short,
        long=long,
        samples=len(idx),
        views=[s.view.name for s in sensors],
        revision=1,
    )
    if reuse:
        data = read(cache / "light.json")
        if data["source"] != spec:
            raise ValueError("Check input signature")
        for key in spec["views"]:
            if data["sha"][key] != digest(cache / (key + ".npz")):
                raise ValueError("Stale shaded field")
        return data
    start = time.monotonic()
    n = normals(v, q)
    info = {}
    sha = {}
    pics = []
    for s in sensors:
        record, row, preview = maps(s, bank, v, n, q, short, long)
        name = s.view.name
        info[name] = row
        print(
            name, round(row["error"], 4), row["contrast"], row["strength"], flush=True
        )
        path = cache / (name + ".npz")
        np.savez(path, **record)
        sha[name] = digest(path)
        pics.append(preview)
    save(
        board(
            [pics],
            title=f"{SUBJECT.title}           •       High-pass shading residual",
            labels=spec["views"],
        ),
        cache / "shading.jpg",
        w=1800,
    )
    data = dict(
        source=spec, sha=sha, observations=info, seconds=time.monotonic() - start
    )
    write(cache / "light.json", data)
    return data


def run(
    label,
    source,
    cache,
    level,
    views,
    short,
    long,
    power,
    cavity,
    radius,
    tension,
    bend,
    cap,
    scale,
    reuse,
    area,
    show,
    consensus,
):
    options = locals().copy()
    start = time.monotonic()
    src = HOME / source
    dest = HOME / label
    if src == dest or long <= short:
        raise ValueError("Check source and scale")
    dest.mkdir(exist_ok=True, parents=True)
    fit, p = load()
    rig = dict(np.load(src / "joints.npz"))
    sensors = instrument(fit, p)
    v, idx, q, free, layers = slice_data(src, level, fit.space)
    cache = HOME / "lights" / cache
    meta = capture(cache, src, sensors, v, q, idx, short, long, level, reuse)
    hinge = ramp(0.161, 0.091, affected(v, rig))
    if area == "joints":
        free *= hinge
    elif area == "blended":
        free *= 0.27 + 0.73 * hinge
    pick, quad = subset(q, free > 0.0001, 4)
    base = v[pick]
    model = LightRelief(base, quad)
    diagnostics = {}
    fields = []
    for s in sensors:
        name = s.view.name
        if name not in views:
            continue
        with np.load(cache / (name + ".npz")) as c:
            normal = c["derivative"][pick]
            weight = c["confidence"][pick] * np.clip(c["facing"][pick], 0, 1) ** power
            fields.append(Shade(normal, c["residual"][pick], weight))
    for observation in model.consensus(fields, cavity, consensus):
        model.add(observation, cavity)
    motion = model.solve(free[pick], radius * 0.001, tension, bend, scale, cap * 0.001)
    for name in views:
        with np.load(cache / (name + ".npz")) as c:
            strength = c["confidence"][pick] * np.clip(c["facing"][pick], 0, 1) ** power
            score = (strength > 0.25) & (free[pick] > 0.5)
            raw = c["residual"][pick]
            pred = model.operator(c["derivative"][pick], cavity) @ dot(motion, model.n)
            diagnostics[name] = dict(
                before=stats(abs(raw[score])), after=stats(abs((raw - pred)[score]))
            )
    r = ratio(base, base + motion, all_halves(quad))
    count = len(crossings(base + motion, triangles(quad)))
    mag = stats(np.linalg.norm(motion[free[pick] > 0.01], axis=1) * 1e3)
    print(
        "displacement mm",
        mag,
        "min area",
        round(float(r.min()), 3),
        "pairs",
        count,
        flush=True,
    )
    report = dict(
        options=options,
        measurements=meta,
        changes=mag,
        contacts=int(count),
        minimum=float(r.min()),
        residual=diagnostics,
    )
    if r.min() < 0.45 or count:
        write(dest / "reject.json", report)
        raise ValueError("Rejected local distortion")
    d = np.zeros_like(layers[-1]["v"])
    d[idx[pick]] = motion
    inherit(src, dest, level, layers[-1], d)
    if show:
        ids, qq = subset(q, affected(v, rig) < 0.176, 2)
        display(v[ids], v[ids] + d[idx[ids]], qq, rig, dest, "clay")
    report["seconds"] = time.monotonic() - start
    print("seconds", round(report["seconds"], 2))
    write(dest / "photo.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--source", default="gradient4")
    cli.add_argument("--views", nargs="+", default=FIT, choices=FIT)
    cli.add_argument("--cache", default="test")
    cli.add_argument("--level", type=int, default=3)
    cli.add_argument("--reuse", action="store_true")
    cli.add_argument("--show", action="store_true")
    cli.add_argument("--consensus", type=float, default=0.0)
    cli.add_argument("--area", default="joints", choices=["joints", "body", "blended"])
    for k, v in dict(
        short=1.9,
        long=14.0,
        power=3.0,
        cavity=24.0,
        radius=17.0,
        tension=0.026,
        bend=0.008,
        cap=1.9,
        scale=1.0,
    ).items():
        cli.add_argument("--" + k, type=float, default=v)
    run(**vars(cli.parse_args()))
