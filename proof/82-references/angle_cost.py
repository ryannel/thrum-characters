"""Measure the marginal value of every colour view on one unchanged rough surface."""

import json
import numpy as np
from bank import BANK, REVIEW, read, updating, image
from footprint import COLOURS, ORBIT, RINGS, observe, projected
from depth.rays import face_geometry
from depth.camera import Camera
from raster import raster
from challenge import mesh
from refits import record
from reference_views import load
from sets import DEVELOPMENT, TEST, reviewed
from sculpt.store import Cache, encode


NAMES = ORBIT[:8]
PRESETS = {k: sum(1 << NAMES.index(v) for v in group) for k, group in RINGS.items()}
POPCOUNT = np.array([v.bit_count() for v in range(256)], dtype=np.uint8)


def rays(surface, frames, source):
    """Reuse the frozen projection. One byte per support kind, one bit per camera."""
    n, area = face_geometry(surface.xyz, surface.faces)
    centres = surface.xyz[surface.faces].mean(1)
    valid = np.zeros(len(n), dtype=np.uint8)
    veto = np.zeros_like(valid)
    for i, (frame, (colour, eligible, blue)) in enumerate(
        zip(frames, observe(source), strict=True)
    ):
        if frame["name"] != NAMES[i]:
            raise ValueError("Wrong camera order")
        camera = Camera(**frame["camera"])
        h, w = frame["shape"]
        grid = np.array(colour.shape[:2][::-1])
        xyz = camera.project(surface.xyz)
        xyz[:, :2] = (xyz[:, :2] + 0.5) * (grid / [w, h]) - 0.5
        z = raster(xyz, surface.faces, *map(int, grid))[2]
        s, b, _ = projected(centres, n, camera, (h, w), grid, z, eligible, blue, colour)
        valid[s > 0] |= 1 << i
        veto[b] |= 1 << i
    return centres, area, valid, veto


def windows(centres, height):
    down = 0.5 - centres[:, 1] / height
    side = np.abs(centres[:, 0]) / height
    return dict(
        body=down >= 0.14,
        centreFront=(side < 0.02)
        & (centres[:, 2] > 0)
        & (down >= 0.23)
        & (down < 0.30),
        upperBack=(side < 0.09) & (centres[:, 2] < 0) & (down >= 0.16) & (down < 0.34),
        sidesAtHip=(side >= 0.055) & (side < 0.111) & (down >= 0.43) & (down < 0.535),
        outerWristBand=(side >= 0.135) & (down >= 0.43) & (down < 0.61),
        ankleAndFoot=down >= 0.92,
    )


def histogram(weights, valid, veto):
    if (valid & veto).any() or (weights < 0).any() or not weights.sum():
        raise ValueError("Invalid area or contradictory single-view evidence")
    pair = valid.astype(np.uint32) + 256 * veto.astype(np.uint32)
    bins = np.bincount(pair, weights=weights)
    return [
        [int(k) % 256, int(k) // 256, round(float(bins[k] / bins.sum()), 12)]
        for k in np.flatnonzero(bins)
    ]


def scores(hist):
    v, b, w = np.array(hist).T
    masks = np.arange(256, dtype=np.uint8)[:, None]
    count = POPCOUNT[v.astype(np.uint8) & masks]
    blocked = (b.astype(np.uint8) & masks) > 0
    categories = dict(
        supported=(count > 0) & ~blocked,
        repeated=(count >= 2) & ~blocked,
        conflict=(count > 0) & blocked,
        blueOnly=(count == 0) & blocked,
        none=(count == 0) & ~blocked,
    )
    return {k: (a * w).sum(1) for k, a in categories.items()}


def titles(value):
    return [label for i, label in enumerate(NAMES) if value & (1 << i)]


def classify(good, blue, mask):
    count = POPCOUNT[good & mask]
    return np.where((blue & mask) > 0, np.where(count > 0, 3, 4), np.minimum(count, 2))


def atlas(surface, frames, good, blue, body, original):
    """Save 8-bit bitsets in two PNG channels. Third is body 0, head 1 or outside 2."""
    cache = Cache(BANK, False)
    output = {}
    for frame in frames:
        angle = frame["name"]
        h, w = frame["shape"]
        cam = Camera(**frame["camera"])
        hit = raster(cam.resample(2).project(surface.xyz), surface.faces, 2 * w, 2 * h)[
            0
        ]
        picture = np.zeros((2 * h, 2 * w, 3), dtype=np.uint8)
        valid = hit >= 0
        tri = hit[valid]
        picture[valid, 0] = good[tri]
        picture[valid, 1] = blue[tri]
        picture[valid, 2] = ~body[tri]
        picture[~valid, 2] = 2
        base = original["frames"][angle]
        output[angle] = dict(
            box=base["box"],
            thumb=base["thumb"],
            images=dict(visibility=image(cache, picture)),
        )
        for tag, mask in PRESETS.items():
            classes = classify(good, blue, mask)
            classes[~body] = 5
            check = np.full((2 * h, 2 * w, 3), [14, 21, 24], dtype=np.uint8)
            check[valid] = COLOURS[classes[tri]]
            if image(cache, check) != base["images"][tag]:
                raise ValueError(f"{angle} {tag} differs from published coverage")
    return output


def study(name):
    stamp = reviewed()[name]["report"]
    report = load(stamp)
    base = read(REVIEW / "catalog.json")[name]["survey-approved"]["key"]
    observed = load(base)
    diagnostic = observed["survey"]
    if (
        diagnostic["report"] != stamp
        or diagnostic["inputs"]["colour"] != report["keys"]["contour"]
    ):
        raise ValueError("Wrong surface coverage record")
    source = load(diagnostic["inputs"]["colour"])
    rig = record(diagnostic["inputs"]["cameraFit"])["frames"]
    surface = mesh(record(diagnostic["inputs"]["relaxed"]))
    c, w, good, blue = rays(surface, rig, source)
    areas = windows(c, report["height"])
    hist = {k: histogram(w * v, good, blue) for k, v in areas.items()}
    saved = diagnostic["probes"]["relaxed"]
    result = {}
    for group, values in hist.items():
        score = scores(values)
        for tag, mask in PRESETS.items():
            if group != "body" and tag != "eight":
                continue
            reference = saved[tag] if group == "body" else saved["bands"][group]
            if any(abs(reference[k] - v[mask]) > 0.000011 for k, v in score.items()):
                raise ValueError(f"Different {name} {tag} {group} counts")
        result[group] = score
    frames = atlas(surface, rig, good, blue, areas["body"], observed)
    row = dict(
        name=name,
        role="colour-subsets",
        kind="body",
        views=NAMES,
        frames=frames,
        inputs=dict(source=base, report=stamp),
        combinations=hist,
    )
    code = Cache(BANK, False).blob(encode(row), "json").split(".")[0]
    with updating(REVIEW / "catalog.json") as index:
        if index[name]["survey-approved"]["key"] != base:
            raise ValueError("Changed source")
        index[name][row["role"]] = dict(
            key=code,
            kind="body",
            views=NAMES,
            report=stamp,
            title="Colour angles · visibility",
        )
    return dict(report=stamp, key=code, source=base), result


def summarize(people):
    results = {}
    for name in people:
        results[name] = study(name)
    curves = {n: d["body"] for n, (_, d) in results.items()}
    mean = {
        k: np.mean([curves[n][k] for n in DEVELOPMENT], axis=0) for k in curves["orla"]
    }

    def values(curve, m):
        return {k: round(float(v[m]), 5) for k, v in curve.items()}

    def entry(m):
        return dict(
            mask=m,
            views=titles(m),
            developmentMean=values(mean, m),
            subjects={n: values(curve, m) for n, curve in curves.items()},
        )

    best = {}
    for k in ("supported", "repeated"):
        best[k] = []
        for n in range(1, 9):
            choices = np.flatnonzero(POPCOUNT == n)
            i = max(
                map(int, choices),
                key=lambda j: (
                    mean[k][j],
                    mean["supported"][j],
                    mean["repeated"][j],
                    -j,
                ),
            )
            best[k].append(entry(i))
    pairs = [
        entry(i)
        for i in range(256)
        if i & PRESETS["four"] == PRESETS["four"] and i.bit_count() == 6
    ]
    losses = {}
    for i, label in enumerate(NAMES):
        m = 255 ^ (1 << i)
        losses[label] = dict(without=m, subjects={})
        for n, (_, r) in results.items():
            losses[label]["subjects"][n] = {
                area: {
                    k: round(float(v[255] - v[m]), 5)
                    for k, v in curve.items()
                    if k in ("supported", "repeated", "conflict")
                }
                for area, curve in r.items()
            }
    return dict(
        keys={n: p for n, (p, _) in results.items()},
        order=NAMES,
        presets=PRESETS,
        best=best,
        cardinalPlusTwo=pairs,
        contribution=losses,
    )


if __name__ == "__main__":
    print(json.dumps(summarize(DEVELOPMENT + TEST), indent=2, allow_nan=False))
