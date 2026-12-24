"""Fit one pair of separate, weight-bearing feet under the existing body cameras."""

import argparse
import time
import numpy as np
from PIL import Image
import cv2
from base import triangles, normals, unit, ramp
from harness.plant import (
    Sole,
    modes,
    Equations,
    edge_rows,
    slope_rows,
    clearances,
    ground,
    supports,
    nearest_gaps,
)
from harness.patch import patch, subset
from harness.elastic import all_halves, limit_operator
from harness.surface import ratio, dot
from harness.contact import crossings
from harness.plant import smooth_modes
from harness.separation import project, planes
from target import SUBJECT, HOME, FIT, write, digest
from details import window
from bind import load
from studio import image, save, board, render
from anatomy_review import draw


def join(a, b):
    # Overlapping side views must count once. Preserve subpixel crop origins.
    if not np.array_equal(a["box"][[1, 3]], b["box"][[1, 3]]) or not np.array_equal(
        a["size"], b["size"]
    ):
        raise ValueError("Check window alignment")
    left = min(a["box"][0], b["box"][0])
    right = max(a["box"][2], b["box"][2])
    h = a["rgb"].shape[0]
    scale = h / (a["box"][3] - a["box"][1])
    width = round((right - left) * scale)
    y, x = np.indices((h, width), dtype="f")
    mass = np.zeros((h, width), "f")
    rgb = np.zeros((h, width, 3), "f")
    nr = np.zeros_like(rgb)
    for record in (a, b):
        x0, y0, x1, y1 = record["box"]
        u = ((x + 0.5) * (right - left) / width + left - x0) * (
            record["rgb"].shape[1] / (x1 - x0)
        ) - 0.5
        w = ramp(-0.6, 39.0, np.minimum(u, record["rgb"].shape[1] - 1 - u))
        w = np.where(
            (mass == 0)
            & (u >= -0.5)
            & (u < record["rgb"].shape[1] - 0.5)
            & ((x < 38) | (x >= width - 38)),
            1.0,
            w,
        )
        mass += w

        def pull(k):
            return cv2.remap(
                record[k].astype("f"),
                u.astype("f"),
                y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        rgb += w[:, :, None] * pull("rgb")
        nr += w[:, :, None] * pull("normal")
    if np.min(mass) < 0.001:
        raise ValueError("Unobserved strip")
    return dict(
        rgb=np.clip(np.rint(rgb / mass[:, :, None]), 0, 255).astype("u1"),
        normal=unit(nr),
        z=np.ones_like(mass),
        size=a["size"],
        box=np.array([left, a["box"][1], right, a["box"][3]]),
    )


def lenses(fit, x, views):
    # Geometry is driven by contours and normals. Do not mix the independent
    # per-crop depth gauges. Depth is tested on its own in the tile study.
    for view in fit.views:
        if view.name in views:
            record = join(window(view.name, "_footA"), window(view.name, "_footB"))
            s = patch(view, x[fit.chunk[view.name]], record)
            s.rgb = record["rgb"]
            yield s


def patch_data(src, st, level, smooth=0.0):
    data = np.load(src / "level0.npz")
    v, q = data["v"], data["q"]
    ids, sub = subset(q, v[:, 1] < 0.282, 2)
    channels = np.zeros((len(ids), 16))
    motion = None
    for i, side in enumerate(("Left", "Right")):
        frame = Sole.from_pose(st, side)
        which = np.flatnonzero(v[ids, 0] * (1 - 2 * i) > 0)
        remap = np.full(len(ids), -1)
        remap[which] = np.arange(len(which))
        local = remap[sub]
        part = local[(local >= 0).all(1)]
        m, n, w = modes(frame, v[ids[which]], part)
        if motion is None:
            motion = np.zeros((len(ids), 3, len(n)))
            names = n
        if n != names:
            raise ValueError("Mismatched toes")
        motion[which] = m
        channels[which, 8 * i : 8 * (i + 1)] = w
    motion = smooth_modes(v[ids], sub, motion, smooth * 0.001)
    base = (ids, motion, channels)
    raw = v[ids]
    for i in range(1, level + 1):
        parent = q
        f = np.load(src / f"level{i}.npz")
        q = f["q"]
        from multires import refinement

        ids, sub, op = refinement(parent, q, ids, sub)
        raw = f["v"][ids]
        motion = (op @ motion.reshape(-1, len(n) * 3)).reshape(len(ids), 3, -1)
        channels = op @ channels
    S = limit_operator(sub, len(ids))
    v = S @ raw
    motion = (S @ motion.reshape(-1, len(n) * 3)).reshape(len(ids), 3, -1)
    return base, names, v, sub, motion, S @ channels


def parts(channels):
    return [channels[:, :8], channels[:, 8:]]


def report(v, q, channels, floor):
    out = []
    for a in parts(channels):
        p = [round(float((v[i, 1].min() - floor) * 1.0e3), 3) for i in supports(v, a)]
        gaps = [
            round(float(d.min() * 1.0e3), 3) for pair, d in nearest_gaps(v, a).values()
        ]
        out.append(dict(feet=p, gaps=gaps))
    return dict(
        contacts=len(crossings(v, triangles(q))),
        anchors=out,
        low=float((v[:, 1].min() - floor) * 1.0e3),
    )


def surface(v, x, q, sensors, crop=True):
    data = {}
    rows = []
    for s in sensors:
        row = []
        mask = s.view.mask
        key = s.view.name
        info = []
        top = 453 if crop else 0
        region = np.indices(mask.shape)[0] >= top
        b = np.array([mask.shape[1], mask.shape[0] - top])
        for p in (v, x):
            buf = draw((p, triangles(q), normals(p, q)), s.view, s.cam)
            hit = buf[0] >= 0
            both = hit & mask & region
            use = both & s.fields["valid"]
            nr = buf[3][use]
            angle = np.degrees(
                np.arccos(np.clip(dot(nr, s.fields["normal"][use]), -1, 1))
            )
            info.append(
                dict(
                    iou=round(
                        float(both.sum() / max(1, ((hit | mask) & region).sum())), 5
                    ),
                    degrees=np.round(np.percentile(angle, [50, 90]), 4).tolist(),
                )
            )
            row.append(image(buf, light=-46, up=37))
        data[key] = info
        pics = []
        for img in (Image.fromarray(s.rgb), *row):
            tile = Image.new("RGB", (590, 284), (34, 42, 49))
            resized = img.crop((0, top, *mask.shape[::-1])).resize(
                tuple(np.rint(b * np.min([590, 284] / b)).astype(int)),
                Image.Resampling.LANCZOS,
            )
            tile.paste(
                resized, ((590 - resized.width) // 2, (284 - resized.height) // 2)
            )
            pics.append(tile)
        rows.append(pics)
    return data, board(
        rows,
        labels=["Reference", "Incoming", "Fitted"],
        title=f"{SUBJECT.title}           •       Feet     /     fixed body cameras",
    )


def studio(v, x, q):
    f = triangles(q)
    rows = []
    for yaw, pitch, lamp in [
        (0, 13, -37),
        (-45, 29, 44),
        (87, 11, -52),
        (6, 68, -39),
        (-37, -67, 44),
    ]:
        row = []
        for pts in [v, x]:
            row.append(
                render(
                    pts * 1000,
                    f,
                    [0.0, 39.0 if abs(pitch) > 54 else 58.0, 74.0],
                    yaw=yaw,
                    pitch=pitch,
                    light=lamp,
                    up=32,
                    span=303 if abs(pitch) > 54 else 234,
                    size=(740, 423),
                )
            )
        rows.append(row)
    return board(
        rows,
        ["Incoming", "Fitted"],
        title=f"{SUBJECT.title}       •       Sole, arch and digit clearance",
    )


def safe(src, base, margin):
    ids, motion, fields = base
    data = np.load(src / "level0.npz")
    p = data["v"][ids]
    inv = np.full(len(data["v"]), -1)
    inv[ids] = np.arange(len(ids))
    q = inv[data["q"]]
    q = q[(q >= 0).all(1)]
    t = all_halves(q)
    comp = np.c_[fields[:, :5], np.zeros(len(p)), fields[:, 8:13]]
    W = comp[t].mean(1)
    lab = np.where(W.max(1) > 0.32, W.argmax(1), -1)
    constraints = (
        planes(p, t, lab, motion, radius=0.0034, minimum=margin * 0.001)
        if margin
        else (None, None)
    )
    return p, q, motion, constraints


def solve(
    v,
    q,
    motion,
    channels,
    sensors,
    names,
    steps,
    slope,
    border,
    plant,
    gap,
    desired,
    guards,
    marks,
    weight,
    relative,
):
    p, ctrl, move, (J0, b0) = guards
    f = triangles(q)
    free = channels[:, 7] + channels[:, 15]
    floor = v[:, 1].min()
    x = np.zeros(len(names))
    logs = []
    for it in range(steps):
        current = v + motion @ x
        eqs = Equations(len(names))
        for s in sensors:
            if border:
                J, d, w = edge_rows(s, current, f, motion, free)
                eqs.add(
                    "edge " + s.view.name,
                    J,
                    d,
                    border * 48 * w / max(w.sum(), 1),
                    0.0029,
                )
            if slope:
                J, d, w = slope_rows(s, current, q, motion, free)
                eqs.add(
                    "normal " + s.view.name,
                    J,
                    d,
                    slope * 48 * w / max(1.0, w.sum()),
                    0.0009,
                )
        if len(marks):
            from distal import pairs

            J, d, w = pairs(marks, x, relative)
            eqs.add("nails", J, d, weight * w, 0.00165)
        for k, a in enumerate(parts(channels)):
            ground(
                eqs, current, motion, a, floor, plant * (0.42 + 0.58 * min(1.0, it / 3))
            )
            clearances(eqs, current, motion, a, gap, desired * 0.001)
        step = eqs.step(x)
        delta = np.clip(x + step * 0.67, -2.8, 2.8) - x
        if J0 is not None:
            delta = project(x + delta, eqs.A, J0, b0) - x
        for attempt in range(8):
            trial = v + motion @ (x + delta)
            area = ratio(v, trial, all_halves(q)).min()
            if J0 is not None:
                low = p + move @ (x + delta)
                area = min(area, ratio(p, low, all_halves(ctrl)).min())
                if area < 0.35 or len(crossings(low, triangles(ctrl))):
                    delta *= 0.5
                    continue
            if area > 0.32 and not len(crossings(trial, f)):
                break
            delta *= 0.5
        else:
            print("backtrack limit", flush=True)
            break
        x += delta
        logs.append(
            dict(
                iteration=it,
                changes=np.linalg.norm(delta),
                area=float(area),
                backtrack=attempt,
                residual=eqs.cost,
            )
        )
        if it % 3 == 0:
            print(
                it,
                "area",
                round(area, 3),
                "change",
                round(float(np.linalg.norm(delta)), 4),
                report(trial, q, channels, floor)["anchors"][0],
                flush=True,
            )
    return x, logs, floor


def fit(
    source,
    label,
    level=1,
    views=FIT,
    steps=12,
    slope=0.65,
    border=1.0,
    plant=1.0,
    gap=1.0,
    desired=0.77,
    smooth=3.6,
    margin=0.38,
    anchors=None,
    weight=1.0,
    relative=False,
):
    started = time.monotonic()
    options = locals().copy()
    src = HOME / source
    dest = HOME / label
    if src == dest or level not in (1, 2) or min(steps, desired) <= 0:
        raise ValueError("Check output, level and fit parameters")
    dest.mkdir(exist_ok=True, parents=True)
    model, c = load()
    base, names, v, q, motion, channels = patch_data(
        src, model.stance(c), level, smooth
    )
    sensors = list(lenses(model, c, views))
    from distal import controls, pairs

    marks = controls(HOME / anchors, src, base, model, c) if anchors else []
    x, logs, floor = solve(
        v,
        q,
        motion,
        channels,
        sensors,
        names,
        steps,
        slope,
        border,
        plant,
        gap,
        desired,
        safe(src, base, margin),
        marks,
        weight,
        relative,
    )
    after = v + motion @ x
    before = report(v, q, channels, floor)
    last = report(after, q, channels, floor)
    if marks:

        def diagnostic(par):
            _, d, _ = pairs(marks, par)
            adjusted = pairs(marks, par, True)[1]
            shape_err = np.linalg.norm(adjusted.reshape(-1, 2), axis=1) * 1.0e3
            front = np.array([ob.name == "front" for ob, *_ in marks])
            err = np.linalg.norm(d.reshape(-1, 2), axis=1) * 1.0e3
            return dict(
                median=float(np.median(err)),
                p90=float(np.percentile(err, 90)),
                mean=float(np.mean(err)),
                front_median=float(np.median(shape_err[front]))
                if front.any()
                else None,
                oblique_relative_median=float(np.median(shape_err[~front]))
                if (~front).any()
                else None,
            )

        before["landmarks"] = diagnostic(np.zeros_like(x))
        last["landmarks"] = diagnostic(x)
    ids, fields, regions = base
    delta = fields @ x
    stats, preview = surface(v, after, q, sensors)
    save(preview, dest / "registration.jpg")
    save(studio(v, after, q), dest / "angles.jpg")
    print("final", last, flush=True)
    avg = np.mean(
        [[[a["iou"], a["degrees"][0]] for a in row] for row in stats.values()], axis=0
    )
    print("reference", avg.round(4).tolist(), flush=True)
    np.savez(dest / "base.npz", idx=ids, d=delta, fields=regions)
    elapsed = time.monotonic() - started
    write(
        dest / "foot.json",
        dict(
            options=options,
            log=logs,
            params=dict(zip(names, x.tolist())),
            floor=floor,
            before=before,
            after=last,
            reference=stats,
            mean=avg.tolist(),
            parent=digest(src / "level0.npz"),
            sha256=digest(dest / "base.npz"),
            seconds=elapsed,
        ),
    )
    print("seconds", round(elapsed, 3), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="levelled")
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--anchors")
    cli.add_argument("--relative", action="store_true")
    cli.add_argument("--weight", type=float, default=1.0)
    cli.add_argument("--steps", type=int, default=12)
    cli.add_argument("--views", nargs="+", default=FIT, choices=FIT)
    for k, v in dict(
        slope=0.65,
        border=1.0,
        plant=1.0,
        gap=1.0,
        desired=0.77,
        smooth=3.6,
        margin=0.38,
    ).items():
        cli.add_argument("--" + k, type=float, default=v)
    fit(**vars(cli.parse_args()))
