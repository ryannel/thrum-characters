"""Transfer native wrinkle paths to the joint regions on the moving, connected skin."""

import argparse
import time
import numpy as np
from PIL import Image
import cv2
from target import SUBJECT, read, HOME, write, digest
from tiles import make_frame
from studio import save, board
from bind import load
from relief import instrument
from harness.patch import mask, subset
from harness.traces import Trace
from harness.ribbons import contours
from harness.surface import visible, ratio, dot
from harness.elastic import all_halves
from harness.contact import crossings
from base import unit, ramp, triangles, normals, catmull
from raster import sample

JOINTS = [
    ("LeftLeg", 11, 9, 13),
    ("RightLeg", 12, 10, 14),
    ("LeftForeArm", 7, 5, 7),
    ("RightForeArm", 8, 6, 8),
]
SIDES = ("front", "rear")


def selected(curves, centre, pitch, axis, hinge):
    """Folds tend to cross a hinge. Exclude long boundary-aligned responses."""
    leg = "Leg" in hinge
    for t, width in curves:
        coords = (t.xy - centre) * pitch
        mid = np.median(coords, axis=0)
        transverse = abs(float(np.dot(unit(coords[-1] - coords[0]), unit(axis))))
        distance = np.linalg.norm(mid)
        strength = float(np.median(t.support))
        if distance > (59 if leg else 36) or transverse > (0.80 if leg else 0.85):
            continue
        side = abs(mid[0] * axis[1] - mid[1] * axis[0]) / np.linalg.norm(axis)
        if side > (47 if leg else 31):
            continue
        length = np.linalg.norm(np.diff(coords, axis=0), axis=1).sum()
        if length < 10.5 or strength < 0.0055:
            continue
        g = np.linalg.norm(coords[0] - coords[-1]) / length
        if g < 0.79:
            continue
        yield t, width


def measure(label, early_clip=False):
    start = time.monotonic()
    fit, x = load()
    bank = read(HOME / "lock.json")
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    records = {"source": bank["fingerprint"], "views": {}}
    pics = {}
    for s in instrument(fit, x):
        key = s.view.name
        if key not in SIDES:
            continue
        frames = records["views"][key] = {}
        original, _ = make_frame(key, bank)
        factor = np.array(original.size) / s.view.size
        pitch = s.view.pitch * 1000 / float(factor.mean())
        p = (s.fields["pose"][:, :2] + 0.5) * factor - 0.5
        for anchor, j, a, b in JOINTS:
            half = int(round(77 / pitch))
            origin = np.rint(p[j]).astype(int) - half
            area = (*origin, *(origin + 2 * half))
            rgb = np.array(original.crop(area))
            valid = mask(rgb)
            items = contours(
                rgb, valid, pitch, minimum=9.0, threshold=0.0075, early_clip=early_clip
            )
            clean = list(selected(items, p[j] - origin, pitch, p[b] - p[a], anchor))
            found = []
            pic = rgb.copy()
            for curve, w in clean:
                xy = curve.xy
                cv2.polylines(
                    pic, [np.rint(xy).astype("i")], False, (0, 218, 206), 2, cv2.LINE_AA
                )
                screen = (origin + xy + 0.5) / factor - 0.5
                found.append(
                    dict(
                        uv=screen.round(6).tolist(),
                        support=curve.support.round(6).tolist(),
                        radius=w,
                    )
                )
            frames[anchor] = found
            pics[key, anchor] = [
                Image.fromarray(a).resize((488, 488), Image.Resampling.LANCZOS)
                for a in (rgb, pic)
            ]
            print(
                key,
                anchor,
                len(items),
                len(clean),
                [round(len(t.xy) * 0.18, 1) for t, _ in clean],
                flush=True,
            )
    rows = [pics["front", key] + pics["rear", key] for key, *_ in JOINTS]
    save(
        board(
            rows,
            labels=["Front", "Selected", "Rear", "Selected"],
            title=f"{SUBJECT.title}         •        Observed traces     /     native image",
        ),
        out / "registration.jpg",
        w=1980,
    )
    records["seconds"] = time.monotonic() - start
    write(out / "hinges.json", records)


def transverse_profile(dist, u, support, width, resolution=0.82):
    # All distances in millimetres. Radius and placement are estimated in the image.
    # This smooth, volume-balanced profile and its vertical scale are hypotheses.
    sigma = np.maximum(resolution, width * 1.16)
    d = dist / sigma
    amp = (0.13 + 0.095 * ramp(0.28, 0.78, width)) * ramp(0.003, 0.019, support) ** 0.5
    ends = ramp(0.0, 0.17, np.minimum(u, 1 - u))
    form = 0.43 * np.exp(-0.5 * (d / 2.95) ** 2) - 1.38 * np.exp(-0.5 * d * d)
    return amp * form * ends


def profile(curve, d, u, quality, width, pitch, resolution, soft):
    val = transverse_profile(d * pitch, u, quality, width, resolution)
    if soft:
        val *= ramp(0.0, 0.32, np.minimum(u, 1 - u)) * (
            0.28 + 0.72 * ramp(0.0025, 0.033, quality)
        )
        val *= 0.48 + 0.52 * ramp(10.0, 23.0, len(curve.xy) * 0.18)
    return val


def affected(v, rig):
    return np.minimum.reduce(
        [np.linalg.norm(v - rig[k][0], axis=1) for k, *_ in JOINTS]
    )


def project(v, q, rig, sensors, bank, resolution=0.82, soft=False):
    n = normals(v, q)
    total = np.zeros(len(v))
    parts = {}
    for s in sensors:
        key = s.view.name
        if key not in SIDES:
            continue
        R, uv, _, vis = visible(s.view, s.cam, v, n, triangles(q))
        broad = unit(sample(s.fields["normal"], uv))
        valid = sample(s.fields["valid"].astype("f"), uv) * vis
        veto = sample(s.fields["exclude"].astype("f"), uv)
        weight = (
            valid
            * (1 - veto)
            * ramp(0.24, 0.56, n @ R[2])
            * ramp(0.49, 0.89, dot(n @ R.T, broad))
        )
        pitch = s.view.pitch * 1e3
        for anchor, j, a, b in JOINTS:
            dist = np.linalg.norm(v - rig[anchor][0], axis=1)
            ids = np.flatnonzero((weight > 0.001) & (dist < 0.112))
            amount = np.zeros(len(v))
            for row in bank["views"][key][anchor]:
                curve = Trace(np.array(row["uv"]), np.array(row["support"]))
                indices, d, u, quality = curve.locate(uv[ids], 9.0 / pitch)
                ii = ids[indices]
                val = profile(
                    curve, d, u, quality, row["radius"], pitch, resolution, soft
                )
                amount[ii] += val
            if soft:
                amount = 0.196 * np.tanh(amount / 0.196)
            amount *= weight * ramp(0.104, 0.074, dist)
            parts[key + "/" + anchor] = dict(
                affected=int(np.sum(abs(amount) > 0.01)),
                range_mm=np.round([amount.min(), amount.max()], 5).tolist(),
            )
            total += amount
    return n * (total * 0.001)[:, None], parts


def signals(path):
    bank = read(path / "hinges.json")
    if bank["source"] != read(HOME / "lock.json")["fingerprint"]:
        raise ValueError("Wrong trace identity")
    fit, p = load()
    return bank, instrument(fit, p)


def display(before, after, q, rig, dest, tag):
    from studio import render

    t = triangles(q)
    for name in ("LeftLeg", "RightLeg", "LeftForeArm", "RightForeArm"):
        joint = rig[name][0] * 1.0e3
        sign = -1 if "Left" in name else 1
        radius = 194 if "Leg" in name else 149
        tiles = []
        for yaw, light in [(0, -56), (24 * sign, 51), (166, -42)]:
            tiles.append(
                [
                    render(
                        v * 1000,
                        t,
                        joint,
                        span=radius,
                        size=(512, 512),
                        yaw=yaw,
                        light=light,
                        up=46,
                    )
                    for v in (before, after)
                ]
            )
        save(
            board(
                tiles,
                title=f"{SUBJECT.title}       "
                + name
                + "      •      geometric relief",
                labels=["Base", "Fold layer"],
            ),
            dest / f"{tag}-{name}.jpg",
            w=1120,
        )


def trial(source, label, observed, level, scale, resolution, soft=False):
    t0 = time.monotonic()
    src = HOME / source
    dest = HOME / label
    if src == dest or level < 3:
        raise ValueError("Use a new preview folder and level >= 3")
    dest.mkdir(exist_ok=True, parents=True)
    rig = dict(np.load(src / "joints.npz"))
    layer = np.load(src / "level3.npz")
    v = layer["v"]
    idx, q = subset(layer["q"], affected(v, rig) < 0.174, 3)
    v = v[idx]
    for _ in range(3, level):
        op, q = catmull(len(v), q)
        v = op @ v
    # Open chart used only for high resolution inspection. The full assembly
    # uses closed-surface limit stencils, with zero displacements at chart edges.
    observed = HOME / observed
    bank, sensors = signals(observed)
    delta, parts = project(v, q, rig, sensors, bank, resolution, soft)
    after = v + delta * scale
    r = ratio(v, after, all_halves(q))
    count = len(crossings(after, triangles(q)))
    print("sample", len(v), r.min(), count, flush=True)
    if count or r.min() < 0.45:
        raise ValueError("Foldover")
    display(v, after, q, rig, dest, "clay")
    stats = dict(
        parts=parts,
        soft=soft,
        scale=scale,
        resolution=resolution,
        level=level,
        min_area=float(r.min()),
        contacts=int(count),
        source=source,
        signal=digest(observed / "hinges.json"),
        seconds=time.monotonic() - t0,
    )
    write(dest / "folds.json", stats)
    print("seconds", stats["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--measure", action="store_true")
    cli.add_argument("--early-clip", action="store_true")
    cli.add_argument("--soft", action="store_true")
    cli.add_argument("--observed", default="kinks")
    cli.add_argument("--source", default="gradient4")
    cli.add_argument("--level", type=int, default=4)
    cli.add_argument("--scale", type=float, default=1.5)
    cli.add_argument("--resolution", type=float, default=0.82)
    args = cli.parse_args()
    if args.measure:
        measure(args.label, args.early_clip)
    else:
        del args.measure, args.early_clip
        trial(**vars(args))
