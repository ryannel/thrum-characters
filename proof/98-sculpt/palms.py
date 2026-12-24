"""Neutral grip fit, local sensor registration and hand detail on the body skin."""

from target import HOME, write
from bind import load
from hands import assign
from harness.digits import Observation, fit_hands, transport, skeleton, restore
from harness.patch import patch
from harness.pose import SIDES
from harness.surface import adjacency, damp_foldovers, ratio
from harness.contact import crossings
from base import triangles, catmull
from studio import save, render, board
from PIL import Image
import numpy as np
import cv2
import argparse
import time

from harness.patch import Tracked, track, evaluate, subset
from relief import integrate
from base import ramp
from multires import limit


def sensors(fit, x, bones):
    s = []
    for ob in fit.views:
        c = x[fit.chunk[ob.name]]
        for side, (_, tag, marks, w, votes) in assign(bones, ob, c).items():
            rec = patch(ob, c, w)
            s.append((Observation(side, rec.view, c, marks, votes), rec, w))
    return s


def outline(sensor, v, f, im, colour):
    hit = sensor.view.raster(v, f, sensor.cam)[0]
    contours, h = cv2.findContours(
        (hit >= 0).astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    cv2.drawContours(im, contours, -1, colour, 4, cv2.LINE_AA)


def inspect_cameras(data, disp, v, q, folder):
    rows = {}
    f = triangles(q)
    for (ob, cam, w), (c, t) in zip(data, disp):
        im = w["rgb"].copy()
        p = cam.cam
        cam.cam = c
        outline(cam, v + t, f, im, (13, 100, 135))
        cam.cam = p
        rows[ob.view.name, ob.side] = Image.fromarray(im).resize(
            (234, 312), Image.Resampling.LANCZOS
        )
    pictures = list(rows.values())
    save(board([pictures[:5], pictures[5:]]), folder / "alignment.jpg")


def bind(data, bones, fit, v, q, folder):
    r = np.stack([skeleton(bones, k) for k in SIDES])
    z, poses, hist = fit_hands(r, [o for o, _, _ in data])
    print("error", hist)
    print("tip delta mm", ((z[0, 4::4] - r[0, 4::4]) * 1000).round(1))
    d, w = transport(v, q, fit.space.skin, fit.space.bones[:-2], r, z)
    va, alpha = damp_foldovers(v, v + d, triangles(q), adjacency(q, len(v))[2])
    print(
        "damping",
        int((alpha < 1).sum()),
        float(alpha.min()),
        "contact",
        len(crossings(va, triangles(q))),
    )
    for side, new in zip(SIDES, z):
        restore(bones, side, new)
    inspect_cameras(data, poses, va, q, folder)
    np.savez(folder / "joints.npz", **bones)
    return va, poses, w


def run(label, source, mode, protect=False):
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    fit, x = load()
    _, bones = fit.stance(x).single()
    data = sensors(fit, x, bones)
    level = np.load(HOME / source / "level0.npz")
    v, q = level["v"], level["q"]
    t = time.monotonic()
    v, poses, w = bind(data, bones, fit, v, q, out)
    tips = np.vstack([skeleton(bones, k)[4::4] for k in SIDES])
    print("aligned", time.monotonic() - t)
    report = {}
    shifts = {}
    for i in range(3):
        layer = np.load(HOME / source / f"level{i}.npz")
        if i:
            op, q = catmull(len(v), q)
            rest = op @ v
            v = rest + layer["delta"]
            w = op @ w
            shifts = {k: op @ field for k, field in shifts.items()}
        else:
            rest = level["v"] - level["delta"]
        before = v.copy()
        for side, sign in zip(SIDES, [1, -1]):
            use = w * (v[:, 0] * sign > 0.0)
            idx, faces = subset(q, use > 0.04, 1)
            pts = v[idx]
            free = ramp(0.055, 0.90, use[idx])
            sensor = []
            metrics = {}
            for (marks, cam, _), (c, offset) in zip(data, poses):
                if marks.side != side or cam.view.name in ("left", "right"):
                    continue
                key = cam.view.name
                cam.cam = c
                col = (key, side)
                if i == 0:
                    shifts[col] = np.tile(offset, (len(v), 1))
                    if mode == "track":
                        field, items = track(cam, pts, faces, free, offset)
                        print(
                            key, side, np.round(items[::3] + items[-1:], 2), flush=True
                        )
                        shifts[col][idx] = field
                delta = shifts[col][idx]
                faceon = key in ("front", "rear")
                quality = 1.0 if faceon else 0.53
                sensor.append(
                    Tracked(cam, pts, faces, delta, quality, 1 if faceon else 0.35)
                )
                metrics[key] = {"before": evaluate(cam, pts, faces, free, offset)}
                if mode == "track":
                    metrics[key]["tracked"] = evaluate(cam, pts, faces, free, delta)
            if mode == "grip":
                report[f"{side}{i}"] = dict(metrics=metrics)
            if mode != "grip":
                detail = dict(
                    radius=[0.012, 0.009, 0.005][i],
                    stiff=0.17,
                    retention=0.105,
                    range_gain=0.21,
                    photo=1.0,
                    edge_gain=0.06 / (2**i),
                    limit=0.005 / (1.65**i),
                    rate=0.68,
                )
                mobility = free
                if mode == "guard":
                    from scipy.spatial import cKDTree

                    dist = cKDTree(tips).query(pts)[0]
                    # Protect the nail groove and terminal pad, preserve the back of the hand.
                    mobility = free * ramp(0.012, 0.029, dist)
                    detail.update(
                        radius=[0.009, 0.006, 0.003][i],
                        edge_gain=0.022 / (2**i),
                        range_gain=0.15,
                        stiff=0.24,
                        retention=0.27,
                        limit=0.003 / (1.6**i),
                    )
                result, logs = integrate(
                    pts,
                    faces,
                    mobility,
                    sensor,
                    [5, 4, 3][i],
                    detail,
                    scale=[0.004, 0.003, 0.0019][i],
                )
                if mode == "guard":
                    from base import normals

                    n = normals(pts, faces)
                    result = (
                        pts
                        + (result - pts)
                        * (0.29 + 0.60 * ramp(-0.55, 0.6, n[:, 2]))[:, None]
                    )
                if mode == "cap":
                    from harness.digits import preserve_caps
                    from base import normals

                    result = preserve_caps(pts, result, skeleton(bones, side))
                    n = normals(pts, faces)
                    result = (
                        pts
                        + (result - pts)
                        * (0.59 + 0.34 * ramp(-0.72, 0.4, n[:, 2]))[:, None]
                    )
                    result, _ = damp_foldovers(
                        pts, result, triangles(faces), adjacency(faces, len(pts))[2]
                    )
                if protect:
                    from harness.shape_guard import layered
                    from harness.digits import form
                    from base import normals

                    proposal = form(
                        result, normals(result, faces), skeleton(bones, side)
                    )
                    result, diagnostic = layered(
                        result, faces, rest[idx], (1.35 * proposal,)
                    )
                    print(side, i, "clearance", diagnostic, flush=True)
                    report[f"{side}{i}clearance"] = diagnostic
                v[idx] = result
                for s in sensor:
                    key = s.view.name
                    offset = next(
                        off
                        for (a, _, _), (c, off) in zip(data, poses)
                        if a.side == side and a.view.name == key
                    )
                    metrics[key]["after"] = evaluate(
                        s.sensor, result, faces, free, offset
                    )
                    if mode == "track":
                        metrics[key]["after_tracked"] = evaluate(
                            s.sensor, result, faces, free, s.delta
                        )
                report[f"{side}{i}"] = dict(metrics=metrics, steps=logs)
                print(
                    i,
                    side,
                    [
                        (r["before"]["deg"][0], r["after"]["deg"][0])
                        for r in metrics.values()
                    ],
                    flush=True,
                )
        a = ratio(before, v, triangles(q))
        count = len(crossings(limit(v, q), triangles(q)))
        print(
            i,
            "min ratio",
            round(a.min(), 3),
            "crossings",
            count,
            "time",
            round(time.monotonic() - t, 1),
            flush=True,
        )
        report[f"level{i}"] = dict(
            min_ratio=float(a.min()),
            crossings=count,
            seconds=round(time.monotonic() - t, 2),
        )
        np.savez(
            out / f"level{i}.npz",
            v=v,
            q=q,
            free=layer["free"],
            delta=v - rest,
            active=w,
        )
        write(out / "palms.json", report)
    np.savez(out / "shifts.npz", **{k + "_" + s: a for (k, s), a in shifts.items()})
    f = triangles(q)

    def focus(side):
        pts = skeleton(bones, side)
        return (0.92 * pts[9] + 0.08 * pts[0]) * 1000

    save(
        board(
            [
                [
                    render(
                        v * 1000,
                        f,
                        focus(SIDES[0]),
                        span=260,
                        size=(392, 436),
                        yaw=a,
                        pitch=b,
                    )
                    for a, b in [(0, 2), (52, 8), (-86, 0), (174, -9)]
                ]
            ]
        ),
        out / "grip.jpg",
    )
    save(
        board(
            [
                [
                    render(
                        v * 1000,
                        f,
                        focus(SIDES[0] if sign > 0 else SIDES[1]),
                        span=246,
                        size=(554, 665),
                        yaw=sign * yaw,
                        pitch=p,
                        light=light,
                    )
                    for yaw, p, light in [(1, -2, 67), (-21, 9, -65), (162, 4, 61)]
                ]
                for sign in [1, -1]
            ]
        ),
        out / "digits.jpg",
    )
    print("done", time.monotonic() - t)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", default="palms")
    cli.add_argument("--source", default="surface")
    cli.add_argument(
        "--mode", choices=("grip", "track", "rigid", "guard", "cap"), default="cap"
    )
    cli.add_argument("--protect", action="store_true")
    args = cli.parse_args()
    run(args.label, args.source, args.mode, args.protect)
