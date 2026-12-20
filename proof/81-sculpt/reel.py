"""Original redistributable geometry control. Never hand these vertices to the fit."""

import numpy as np
from depth.camera import Camera
from depth.rays import face_geometry, View
from raster import raster
from sculpt.evidence import orbit


def target(stop):
    # Revolve an ordered radial section. Duplicate no seams.
    profile = [
        (0.095, -0.5),
        (0.43, -0.5),
        (0.43, -0.38),
        (0.26, -0.38),
        (0.26, 0.38),
        (0.43, 0.38),
        (0.43, 0.5),
        (0.095, 0.5),
    ]
    profile += [(0.095, 0.035), (0.095, -0.035)]
    n = 160
    theta = np.arange(n) * 2 * np.pi / n
    v = np.vstack(
        [
            np.column_stack([r * np.cos(theta), np.full(n, y), -r * np.sin(theta)])
            for r, y in profile
        ]
    )
    faces = []
    for k in range(len(profile)):
        if stop and k == 8:
            continue
        a = k * n
        b = ((k + 1) % len(profile)) * n
        for i in range(n):
            j = (i + 1) % n
            faces.extend([[a + i, a + j, b + j], [a + i, b + j, b + i]])
    if stop:
        # Keep the new centre out of the side wall and close both inner rings.
        v = np.vstack([v, [0, 0.035, 0], [0, -0.035, 0]])
        for i in range(n):
            j = (i + 1) % n
            faces.extend(
                [[8 * n + i, 8 * n + j, 10 * n], [9 * n + j, 9 * n + i, 10 * n + 1]]
            )
    return v, np.array(faces)


def observe(recipe, stop=False):
    v, t = target(stop)
    n, _ = face_geometry(v, t)
    w, h = recipe["pixels"]
    for spec in recipe["cameras"]:
        cam = Camera(
            orbit(*spec["angle"]), min(w, h) * 0.69, [(w - 1) / 2, (h - 1) / 2, 0]
        )
        hit, _, z = raster(cam.project(v), t, w, h)
        mask = hit >= 0
        normals = (n[hit] @ cam.R.T).astype("f")
        normals[~mask] = 0
        z[~mask] = 0
        o = View(spec["name"], cam, z, mask, normals, foreground=mask)
        light = 0.55 + 0.4 * (normals @ [-0.55, 0.5, 0.65])
        image = (light[:, :, None] * [226, 132, 52]).astype("uint8")
        image[~mask] = 255
        yield o, image, dict(angle=spec["angle"])


def open_reel():
    return target(False)


def stopped_reel():
    return target(True)
