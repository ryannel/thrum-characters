"""Anatomical and measured hand layers, independent of UV layout."""

from target import HOME, write, digest
from bind import load
from palms import sensors
from harness.digits import fit_hands, skeleton, form
from harness.patch import track, subset
from harness.furrows import lines
from harness.pose import SIDES
from harness.surface import visible, ratio
from harness.contact import crossings
from base import triangles, normals, catmull, ramp, unit
from raster import sample
from studio import save, render, board
from scipy.spatial import cKDTree
from multires import limit
import numpy as np
import argparse
import time


def conditions():
    fit, x = load()
    _, bones = fit.stance(x).single()
    data = sensors(fit, x, bones)
    r = np.stack([skeleton(bones, k) for k in SIDES])
    z, poses, hist = fit_hands(r, [o for o, _, _ in data])
    return {
        (ob.side, cam.view.name): (cam, w, pose)
        for (ob, cam, w), pose in zip(data, poses)
        if cam.view.name in ("front", "rear")
    }


def measurements(cam, w, c, delta, v, q, free, side, points, steps=6):
    cam.cam = c
    disp, logs = track(cam, v, q, free, delta, steps=steps)
    pose = v + disp
    R, uv, _, vis = visible(cam.view, cam.cam, pose, normals(pose, q), triangles(q))
    predicted = normals(pose, q) @ R.T
    normal = unit(sample(cam.fields["normal"], uv))
    confidence = ramp(0.46, 0.93, (predicted * normal).sum(1)) * ramp(
        0.38, 0.72, predicted[:, 2]
    )
    trust = vis * confidence * sample(cam.fields["valid"].astype("f"), uv)
    # Restrict the optical estimate to flexion zones and the palm.
    tip = cKDTree(points[4::4]).query(v)[0]
    knuckle = cKDTree(np.concatenate([points[1::4], points[2::4], points[3::4]])).query(
        v
    )[0]
    palmar = cam.view.name == "front"
    zone = np.ones(len(v)) if palmar else (0.17 + 0.83 * ramp(0.022, 0.010, knuckle))
    trust *= ramp(0.012, 0.019, tip) * ramp(0.05, 0.81, free) * zone
    img = lines(w["rgb"], cam.view.mask, cam.view.pitch * 1000)
    print(
        side, cam.view.name, "tracking", np.array(logs)[::3].round(2), "mm", flush=True
    )
    return dict(uv=uv, weight=trust, image=img)


def attributes(source, dest):
    data = conditions()
    for side, sign in zip(SIDES, [1, -1]):
        level = np.load(source / "level1.npz")
        pts = level["v"]
        use = level["active"] * (sign * pts[:, 0] > 0)
        idx, q = subset(level["q"], use > 0.01, 2)
        v = pts[idx]
        points = skeleton(np.load(source / "joints.npz"), side)
        free = ramp(0.05, 0.9, use[idx])
        attrib = {}
        for name in ("front", "rear"):
            cam, w, (c, t) = data[side, name]
            obs = measurements(cam, w, c, t, v, q, free, side, points)
            attrib.update({name + "_" + k: a for k, a in obs.items()})
        np.savez(
            dest / (side + ".npz"), idx=idx, q=q, free=free, points=points, **attrib
        )


def propagate(layer, op):
    new = dict(layer)
    for k in ("free", "front_uv", "front_weight", "rear_uv", "rear_weight"):
        new[k] = op @ layer[k]
    return new


def detail(v, q, obs, mode="planar"):
    d = np.zeros(len(v))
    for k in ("front", "rear"):
        d += sample(obs[k + "_image"], obs[k + "_uv"]) * obs[k + "_weight"]
    free = obs["free"]
    n = normals(v, q)
    base = form(v, n, obs["points"], mode=mode) * free[:, None]
    if mode != "raw":
        from harness.surface import adjacency, surface_spacing

        _, _, D = adjacency(q, len(v))
        L = D.T @ D
        steps = np.clip((0.0012**2) / surface_spacing(D, v), 0.06, 1.0)
        for _ in range(6):
            base -= 0.44 * steps[:, None] * (L @ base) / L.diagonal()[:, None]
    return n, base, d * 0.001


def test(source, dest, side, level, mode):
    data = np.load(source / "level1.npz")
    s = dict(np.load(dest / (side + ".npz")))
    v = data["v"][s["idx"]]
    q = s["q"]
    field = np.load(source / "level2.npz")
    # Match the exact next-level chart vertex IDs (including midpoints).
    full = field["q"].reshape(-1, 4, 4)
    corr = np.full(len(data["v"]), -1)
    corr[s["idx"]] = np.arange(len(v))
    selected = (corr[data["q"]] >= 0).all(1)
    faces = corr[data["q"][selected]]
    if not np.array_equal(faces, q):
        raise ValueError("Unexpected patch boundary")
    for lvl in range(2, level + 1):
        op, q = catmull(len(v), q)
        s = propagate(s, op)
        if lvl == 2:
            mapping = np.empty(op.shape[0], int)
            mapped = full[selected].ravel()
            mapping[q.ravel()] = mapped
            if (mapping[q.ravel()] != mapped).any():
                raise ValueError("Ambiguous mapping")
            v = field["v"][mapping]
        else:
            v = op @ v
    n, base, d = detail(v, q, s, mode)
    tri = triangles(q)
    mesh = v + base + n * d[:, None]
    for label, check in [("before", v), ("volume", v + base), ("lines", mesh)]:
        hit = crossings(check, tri)
        if len(hit):
            p = check[tri[hit[:, 0]]].mean(1)
            dist, idx = cKDTree(s["points"]).query(p)
            print(
                label,
                len(hit),
                "nearest",
                np.unique(idx, return_counts=True),
                np.percentile(abs(p) * 1.0e3, [5, 95], axis=0).round(),
                flush=True,
            )
    count = len(crossings(mesh, tri))
    area = ratio(v, mesh, tri)
    print(
        side,
        "vertices",
        len(v),
        "base mm",
        (base.min() * 1000, base.max() * 1000),
        "line mm",
        d.min() * 1000,
        "ratio",
        area.min(),
        "crossings",
        count,
        flush=True,
    )
    focus = s["points"][9] * 1000
    focus[1] += 6
    rows = []
    for move in [n * 0, base, base + n * d[:, None]]:
        a = limit(v + move, q)
        rows.append(
            [
                render(
                    a * 1000,
                    tri,
                    focus,
                    span=212,
                    size=(508, 599),
                    yaw=y,
                    pitch=p,
                    light=lamp,
                    up=26,
                )
                for y, p, lamp in [(0, 0, -66), (181, -4, 68), (155, 6, -62)]
            ]
        )
    save(board(rows), dest / (side + ".jpg"))
    return dict(
        points=len(v),
        ratio=float(area.min()),
        crossings=count,
        depth=float(d.min() * 1000),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", default="folds")
    cli.add_argument("--source", default="cap")
    cli.add_argument("--level", type=int, default=3)
    cli.add_argument("--reuse", action="store_true")
    cli.add_argument("--mode", choices=("raw", "planar"), default="planar")
    args = cli.parse_args()
    source = HOME / args.source
    dest = HOME / args.label
    dest.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    if not args.reuse:
        attributes(source, dest)
    report = {k: test(source, dest, k, args.level, args.mode) for k in SIDES}
    write(
        dest / "detail.json",
        dict(
            stats=report,
            level=args.level,
            source=digest(source / "level2.npz"),
            seconds=round(time.monotonic() - t, 2),
        ),
    )
