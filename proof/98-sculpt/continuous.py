"""Fit and test the connected surface at each subdivision, including contact."""

from target import HOME, write, read
from bind import load
from relief import instrument, integrate, confidence, metrics
from harness.surface import (
    unpinch,
    body_quads,
    visible,
    adjacency,
    ratio,
    surface_spacing,
)
from harness.contact import relax, crossings
from multires import limit
from raster import sample
from base import triangles, normals, catmull, ramp
import numpy as np
import time


def coverage(v, q, sensors):
    n = normals(v, q)
    w = np.zeros(len(v))
    for s in sensors:
        R, uv, z, good = visible(s.view, s.cam, v, n, triangles(q))
        veto = sample(s.fields["exclude"].astype("f"), uv)
        w = np.maximum(w, veto * good)
    return w


def broad_only(v, q, veto):
    # Under a mark, replace unsupported small template peaks with a local tangent.
    # Work in 3D. Neither the crop boundary nor the mark defines a crease.
    a, b, D = adjacency(q, len(v))
    L = D.T @ D
    degree = np.array(L.diagonal())
    pos = v.copy()
    h = surface_spacing(D, v) ** 0.5
    blend = ramp(0.15, 0.83, veto) * ramp(0.015, 0.006, h)
    for t in range(10):
        pos -= 0.49 * blend[:, None] * (L @ pos) / degree[:, None]
    return pos


def run(name="surface"):
    d = HOME / name
    d.mkdir(exist_ok=True, parents=True)
    fit, x = load()
    s = instrument(fit, x)
    q = body_quads()
    if read(HOME / "lock.json").get("surface") == "complete-rgb-person-v3":
        from harness.shape_guard import fitted

        v, guard = fitted(fit, x, q)
        if any(
            guard[key]["pairs"] or guard[key]["reversed"] for key in ("after", "limit")
        ):
            raise ValueError(f"Unresolved material fold. {guard}")
        free = confidence(v, fit.space.skin, fit.space.bones)
        report = dict(initial=guard["initial"], material=guard)
    else:
        v = unpinch(fit.stance(x))
        free = confidence(v, fit.space.skin, fit.space.bones)
        veto = coverage(v, q, s)
        v = broad_only(v, q, veto)
        free *= 1 - 0.92 * ramp(0.15, 0.84, veto) * ramp(
            0.016, 0.006, np.sqrt(surface_spacing(adjacency(q, len(v))[2], v))
        )
        v, initial = relax(v, q)
        report = dict(initial=initial)
    for level in range(3):
        t = time.monotonic()
        if level:
            op, q = catmull(len(v), q)
            v = op @ v
            free = op @ free
        options = dict(range_gain=0.28)
        if level:
            options = dict(
                radius=0.021 if level == 1 else 0.010,
                stiff=0.22,
                retention=0.14,
                range_gain=0.12 / level,
                photo=1.0,
                edge_gain=0.047 / level,
                limit=0.011 / level,
            )
        ref = v.copy()
        v, steps = integrate(
            ref,
            q,
            free,
            s,
            [6, 4, 3][level],
            options,
            scale=[0.010, 0.008, 0.004][level],
        )
        v, history = relax(v, q, limit=5)
        minimum = ratio(ref, v, triangles(q)).min()
        count = len(crossings(limit(v, q), triangles(q)))
        label = f"level{level}"
        report[label] = dict(
            contacts=history,
            evaluated=count,
            area=float(minimum),
            metrics=metrics(v, q, s),
            seconds=round(time.monotonic() - t, 2),
        )
        np.savez(d / (label + ".npz"), v=v, q=q, free=free, delta=v - ref)
        print(
            level,
            history,
            "after smoothing",
            count,
            "min area",
            minimum,
            report[label]["seconds"],
            "s",
            flush=True,
        )
        write(d / "surface.json", report)


if __name__ == "__main__":
    run()
