"""Coarse bounded mask registration. Cardinal anchors supply the proxy, not a template."""

from dataclasses import replace
import cv2
import numpy as np
from raster import raster
from depth.camera import Camera
from .evidence import orbit, iou
from .hull import extract, sample_grid


def search(o, angles, proxy):
    factor = 124 / max(o.z.shape)
    cam = o.camera.resample(factor)
    target = cv2.resize(
        o.foreground.astype("uint8"),
        None,
        fx=factor,
        fy=factor,
        interpolation=cv2.INTER_AREA,
    ).astype(bool)
    h, w = target.shape

    def loss(params):
        a, b, scale, dx, dy = params
        v = proxy.xyz @ orbit(a, b).T
        v *= [cam.scale * scale, -cam.scale * scale, 1]
        v += cam.offset + [dx, dy, 0]
        mask = raster(v, proxy.faces, w, h)[0] >= 0
        return (
            1 - iou(mask, target) + 0.01 * abs(scale - 1) + 0.0001 * (abs(dx) + abs(dy))
        )

    a, b = angles
    x = [a, b, 1, 0, 0]
    start = best = loss(x)
    limits = [
        (a - 23, a + 23),
        (-15, 15) if b == 0 else (1, 58) if b > 0 else (-58, -1),
        (0.85, 1.25),
        (-10, 10),
        (-10, 10),
    ]
    for radii in [
        [6, 6, 0.05, 2, 2],
        [3, 3, 0.025, 1, 1],
        [1.5, 1.5, 0.0125, 0.5, 0.5],
    ]:
        for _ in range(3):
            for i in [3, 4, 0, 1, 2]:
                v = x[i]
                lo, hi = limits[i]
                for sign in (-1, 1):
                    q = x.copy()
                    q[i] = float(np.clip(v + sign * radii[i], lo, hi))
                    score = loss(q)
                    if score < best:
                        x, best = q, score
    a, b, k, dx, dy = x
    camera = Camera(
        orbit(a, b),
        o.camera.scale * k,
        o.camera.offset + np.array([dx, dy, 0]) / factor,
    )
    return replace(o, camera=camera), dict(
        angle=[a, b], zoom=k, initialLoss=start, finalLoss=best
    )


def align(pairs, rows, anchors, used, bounds, step):
    if not set(anchors) <= set(used):
        raise ValueError("Withheld anchors cannot calibrate the fit")
    seed = [o for o, _ in pairs if o.name in anchors]
    proxy, _ = extract(*sample_grid(seed, bounds, step), step)
    aligned = []
    for (o, rgb), row in zip(pairs, rows, strict=True):
        row["nominalCamera"] = o.camera.record()
        if o.name in used and o.name not in anchors:
            o, row["search"] = search(o, row["angle"], proxy)
        aligned.append((o, rgb))
    return aligned
