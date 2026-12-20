"""Source-only, whole-camera consistency. No surface or region labels."""

import numpy as np
from scipy.spatial.transform import Rotation
from depth.shell.calibrate import camera_at, Plate


def around(c, pivot, axis, angle, span):
    turn = Rotation.from_rotvec(axis * np.radians(angle)).as_matrix()
    w = Rotation.from_matrix(c.R @ turn @ c.R.T).as_rotvec()
    return camera_at(c, np.r_[w, np.zeros(4)], pivot, span)


def shift(c, front, span, degrees, origin=(0, 0, -0.35)):
    pivot = span * np.array(origin) @ front.R
    axis = -front.R[1] * np.sign(c.R[2] @ front.R[0])
    return around(c, pivot, axis, degrees, span)


def markers(s, images):
    """Measure reprojection of independent colour landmarks. Fit is sensor-only."""
    from clay.registration import inputs

    panels, _, _ = inputs(s.path)

    def xy(e):
        p = panels[e.name]
        return (p.points + 0.5) * (
            np.array(e.domain.shape[::-1]) / np.array([p.w, p.h])
        ) - 0.5

    def xyz(e):
        uv = xy(e)
        r = max(1, round(e.camera.scale * 0.02 * s.fixture.span))

        def gauge(x, y):
            sl = np.s_[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
            data = e.z[sl][e.valid[sl]]
            return np.median(data) if len(data) else np.nan

        z = np.array([gauge(x, y) for x, y in np.rint(uv).astype(int)])
        return e.camera.unproject(np.c_[uv, z])

    world = xyz(images[0])

    def measure(e, c):
        if getattr(panels[e.name], "points", None) is None:
            return None
        err = (c.project(world)[:, :2] - xy(e)) / c.scale

        def quantify(group):
            return np.nanpercentile(np.linalg.norm(err[group], axis=1), [50, 90])

        return np.round(
            np.r_[
                quantify([33, 263, 133, 362, 468, 473, 61, 291]),
                quantify([78, 308, 105, 334, 159, 386, 145, 374, 37, 267, 152, 1, 4]),
                quantify(np.arange(478)),
            ],
            2,
        )

    return measure


def scan(s, images, angles, keys=("left45", "right45")):
    measure = markers(s, images)
    from depth.shell.calibrate import link

    span = s.fixture.span
    panels = [Plate(e, span, span * 0.014, 3, True) for e in images]

    def pose(p, c):
        p.cams = [c]
        p.world = c.unproject(p.xyz)[None]
        p.normal = (p.local @ c.R)[None]

    for p in panels:
        pose(p, p.e.camera)

    def err(a, b):
        values = link(a, b, span)
        if values is None:
            return [0] * 5
        d, n, out, seen, hits = values
        return [
            len(d),
            round(np.median(d), 1),
            round(np.median(n), 1),
            len(out),
            round(np.sum(out)),
        ]

    for a in panels:
        if a.e.name not in keys:
            continue
        views = [
            p
            for p in panels
            if 0.36 < p.e.camera.R[2] @ a.e.camera.R[2] < 0.99 and p.e.silhouette
        ]
        print(a.e.name, [b.e.name for b in views], flush=True)
        for degrees in angles:
            c = shift(a.e.camera, images[0].camera, span, degrees)
            pose(a, c)
            print(degrees, measure(a.e, c), *[err(a, b) + err(b, a) for b in views])
        pose(a, a.e.camera)
