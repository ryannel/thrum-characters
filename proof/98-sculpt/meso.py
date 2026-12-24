"""Integrate measured local gradients on the connected surface while preserving articulation."""

from target import HOME, write, digest
from details import window
from likeness import reload
from multires import limit
from studio import save, board
from harness.patch import subset, evaluate
from harness.facial_relief import Register, guides, shield
from harness.relieffit import Observation, gradients
from harness.optics import shell
from harness.contact import crossings
from harness.surface import ratio
from base import triangles, normals, ramp, unit, catmull
import numpy as np
import cv2, argparse, time, shutil


def portrait(v, q, eyes):
    # Independent clay preview. Use fresh Blender readbacks before any promotion.
    from inspect_master import render

    t = triangles(q)
    palette = np.zeros(len(t), int)
    for side in ["Left", "Right"]:
        c, r = eyes[side]
        x, f, m = shell(r)
        t = np.vstack([t, f + len(v)])
        v = np.vstack([v, c + x])
        palette = np.r_[palette, m + 1]
    central = (eyes["Left"][0] + eyes["Right"][0]) * 0.5
    vv = v * 1000
    focus = central * 1000 + [0, -22, -16]
    return [
        render(
            vv,
            t,
            palette,
            focus=focus,
            size=(560, 596),
            span=184,
            yaw=yaw,
            pitch=pitch,
            light=light,
            up=up,
        )
        for yaw, pitch, light, up in [
            (0, 0, -39, 33),
            (-33, -8, 14, 28),
            (42, 8, -52, 36),
        ]
    ]


def load(folder):
    layers = [dict(np.load(folder / f"level{i}.npz")) for i in range(3)]
    data = layers[-1]
    q = data["q"]
    v = limit(data["v"], q)
    eyes = dict(np.load(folder / "blink.npz"))
    free = guides(layers[0]["v"], eyes)
    for a in layers[:-1]:
        op, quad = catmull(len(free), a["q"])
        free = op @ free
    if not np.array_equal(q, quad):
        raise ValueError("Check hierarchy")
    free = free * shield(v, eyes)
    free *= ramp(v[747, 1] - 0.015, v[747, 1] + 0.025, v[:, 1]) * ramp(
        v[133, 1] + 0.087, v[133, 1] + 0.023, v[:, 1]
    )
    return layers, v, q, free, eyes


def collect(v, q, idx, quad, warp, blur, other, axis):
    cams = reload(v, HOME / "lenses")
    s = cams["front"]
    observations = []
    keys = [("front", 1.0)]
    if other:
        keys += [("left45", other), ("right45", other)]
    for key, weight in keys:
        frame = cams[key]
        normal = window(key)["normal"]
        if blur > 0:
            normal = unit(cv2.GaussianBlur(normal, (0, 0), blur))
        reg = Register(v, frame) if warp and len(frame.marks) else None
        observations.append(Observation(frame, normal, weight, reg))
    n = normals(v[idx], quad)
    from harness.orbit import rotate

    aim = rotate(s.camera[0][None])[0][2]
    action = unit((1.0 - axis) * n + axis * aim)
    field = gradients(v[idx], quad, observations, action)
    return cams, field


def run(
    source,
    label,
    radius=6.0,
    warp=True,
    scale=1.0,
    blur=0.42,
    other=0.0,
    axis=0.64,
    membrane=0.04,
    bend=0.01,
    maximum=1.85,
):
    report = dict(options=locals().copy())
    start = time.monotonic()
    src = HOME / source
    dest = HOME / label
    if src == dest:
        raise ValueError("Keep the control")
    dest.mkdir(exist_ok=True, parents=True)
    layers, v, q, free, eyes = load(src)
    idx, quad = subset(q, free > 0.0001, 6)
    cams, field = collect(v, q, idx, quad, warp, blur, other, axis)
    d = field.solve(free[idx], radius * 0.001, membrane, bend, scale, maximum * 0.001)
    data = layers[-1]
    tri = triangles(quad)
    from harness.elastic import limit_operator
    from harness.elastic import all_halves
    from harness.surface import damp_foldovers

    baseline = data["v"][idx]
    op = limit_operator(quad, len(idx))
    t = all_halves(quad)
    W = np.ones(len(d))
    raw = ratio(baseline, baseline + d, t)
    if raw.min() < 0.4:
        pp = cams["front"].raw(baseline[t[raw < 0.4]].mean(1))
        print(
            "at risk",
            len(pp),
            np.percentile(pp[:, :2], [0, 50, 100], axis=0),
            flush=True,
        )
    for it in range(9):
        moved, w = damp_foldovers(baseline, baseline + d, t, field.D, 0.45)
        d *= w[:, None]
        W *= w
        after = ratio(v[idx], v[idx] + op @ d, t)
        if after.min() > 0.36:
            break
        w = damp_foldovers(v[idx], v[idx] + op @ d, t, field.D, 0.47)[1]
        d *= w[:, None]
        W *= w
    displacement = op @ d
    report["damped"] = int(sum(W < 0.99))
    pred = v[idx] + displacement
    r = ratio(v[idx], pred, tri)
    report.update(
        changed=len(idx),
        active=int(np.sum(free > 0.001)),
        adjustment_mm=np.percentile(np.linalg.norm(d, axis=1) * 1000, [50, 90, 99, 100])
        .round(3)
        .tolist(),
        min_area=round(float(r.min()), 4),
        contacts=len(crossings(pred, tri)),
        raw_pairs=len(crossings(data["v"][idx] + d, tri)),
    )
    print(label, report, flush=True)
    report["measurements"] = {}
    for name in ["front", "left45", "right45"]:
        s, offset = cams[name].fitted()
        report["measurements"][name] = [
            evaluate(s, p, quad, free[idx], offset) for p in (v[idx], pred)
        ]
        print(name, [a["deg"] for a in report["measurements"][name]], flush=True)
    # Explicitly include the apertures, even when immutable.
    mesh = v.copy()
    mesh[idx] = pred
    ii, ff = subset(q, v[:, 1] > v[747, 1] - 0.057, 2)
    save(
        board([portrait(v[ii], ff, eyes), portrait(mesh[ii], ff, eyes)]),
        dest / "compare.jpg",
        1680,
    )
    if not (report["contacts"] or report["raw_pairs"]) and report["min_area"] > 0.20:
        for name in [
            "joints.npz",
            "face.npz",
            "blink.npz",
            "oral.npz",
            "level0.npz",
            "level1.npz",
        ]:
            shutil.copyfile(src / name, dest / name)
        data["v"][idx] += d
        data["delta"][idx] += d
        np.savez(dest / "level2.npz", **data)
    report["parent"] = digest(src / "level2.npz")
    report["seconds"] = time.monotonic() - start
    write(dest / "meso.json", report)
    print("seconds", report["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--source", default="vent9")
    cli.add_argument("--warp", action=argparse.BooleanOptionalAction, default=True)
    for k, a in [
        ("radius", 6.0),
        ("scale", 1.0),
        ("blur", 0.42),
        ("other", 0.0),
        ("axis", 0.64),
        ("membrane", 0.04),
        ("bend", 0.01),
        ("maximum", 1.85),
    ]:
        cli.add_argument("--" + k, type=float, default=a)
    run(**vars(cli.parse_args()))
