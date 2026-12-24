"""Small neutral camera update from surface orientations, depth and skull outline.

The geometry and expression remain fixed. Update the same six parameters
for both profiles using the same weights. Never use a lip, tooth or tongue
annotation. Corrections are in millimetres, degrees and log percent.
"""

import cv2
from inspection.projection import draw, unit
from inspection.measure import blur, support
import numpy as np
from scipy.optimize import least_squares


def align(
    rig, plane, reading, *, scale=0.8, depth=0.45, sil=2.0, steps=9, marks=0.5, chin=4.5
):
    if (
        type(steps) is not int
        or not 1 <= steps <= 32
        or not np.isfinite([scale, depth, sil, marks, chin]).all()
        or min(scale, depth, sil, marks, chin) < 0
        or not scale + depth
        or not sil
        or reading.z.shape != plane.size[::-1]
        or reading.valid.dtype != bool
        or reading.valid.shape != reading.z.shape
        or reading.normal.shape != reading.z.shape + (3,)
        or not np.isfinite(reading.z).all()
        or not np.isfinite(reading.normal).all()
        or rig.fg.shape != reading.z.shape
    ):
        raise ValueError("Check fixed neutral fields")
    if not np.allclose(plane.center, (rig.base.size - 1) * 0.5) or not np.allclose(
        rig.base.size * plane.pitch, np.asarray(plane.size) * plane.step
    ):
        raise ValueError("Use the full calibration plane")
    start = np.zeros(6)
    p = rig.pts
    R = rig.pivot
    prior = np.array([4.0, 4.0, 5.0, 4.0, 4.0, 3.0])
    weights = support(reading.valid, plane.step, 0.72)
    x = start
    logs = []
    last = None
    for i in range(steps):
        c = rig.calc(x)
        screen = draw(c, plane, p, rig.tri, np.ones(len(rig.tri), "B"))
        xyz = screen.sample(p, rig.tri)
        yy = xyz[:, :, 1] - rig.y0
        zz = xyz[:, :, 2] - R[2]
        use = (
            (screen.hit >= 0)
            & (screen.normal[:, :, 2] > 0.23)
            & weights
            & (yy > 20.0)
            & (yy < 121.0)
            & (zz > -9.0)
        )
        step = max(1, int(round(1.45 / plane.step)))
        mask = np.zeros(use.shape, bool)
        mask[::step, ::step] = True
        use = use & mask
        if use.sum() < 200:
            raise ValueError("Missing surface")
        # Rebuild visible points and local normal directions after each
        # bounded camera step. A frozen visibility map fails near the nose.
        pts = xyz[use].astype(float)
        norm = screen.normal[use] @ c.R
        nose = (pts[:, 2] > R[2] + 46) & (np.abs(pts[:, 0]) < 21.0)
        # Sample upper silhouette at adjacent projected points as well.
        line, _ = rig.edge(c)
        if len(line) < 60:
            raise ValueError("Need upper outline")
        hit = screen.hit >= 0
        ridge = hit & (cv2.erode(hit.astype("B"), np.ones((3, 3), "B")) == 0)
        jaw = xyz[ridge & (yy < -27.0) & (yy > -68.0) & (zz > -24.0)]
        nj = len(jaw)
        if nj:
            line = np.vstack([line, jaw])
        noseedge = (
            (line[:, 2] > R[2] + 49.0)
            & (line[:, 1] < rig.y0 + 95)
            & (line[:, 1] > rig.y0 + 18.0)
        )
        sw = np.sqrt(90.0 / len(line)) * sil * (1.0 + 2.8 * noseedge)
        if nj:
            sw[-nj:] *= chin
        w = np.sqrt(420.0 / len(pts)) * np.where(nose, 1.35, 1.0)
        width = (2.4 if i < steps * 0.45 else 0.95) / plane.step
        if last != width:
            last = width
            target = np.dstack(
                (
                    unit(blur(reading.normal, reading.valid, width)),
                    blur(reading.z, reading.valid, width),
                )
            )
            derivatives = np.gradient(target, axis=(1, 0))
        values = target[use].astype(float)
        gx, gy = [a[use] for a in derivatives]
        baseuv = plane.uv(c.project(pts)[:, :2])

        def changes(a):
            camera = rig.calc(a)
            q = camera.project(pts)
            du = plane.uv(q[:, :2]) - baseuv
            model = norm @ camera.R.T
            reference = values + du[:, 0, None] * gx + du[:, 1, None] * gy
            # The point-map offset is unobservable. Remove a robust
            # constant per camera, preserving local variation in depth.
            gap = q[:, 2] - reference[:, 3]
            dz = gap - np.median(gap)
            slope = (model - reference[:, :3]) * w[:, None]
            return np.r_[
                a / prior,
                0.65 * (a - x) / [1.4, 1.4, 2.0, 2.0, 2.0, 2.0],
                rig.sil(camera, line) * sw / 1.8,
                rig.data(camera).ravel() * marks / 2.0,
                slope.ravel() * scale / 0.155,
                dz * w * depth / 2.5,
            ]

        bound = prior * 2.0
        stepbound = np.array([1.8, 1.8, 2.1, 2.1, 1.9, 1.7])
        r = least_squares(
            changes,
            x,
            bounds=(
                np.maximum(-bound, x - stepbound),
                np.minimum(bound, x + stepbound),
            ),
            loss="soft_l1",
            f_scale=0.48,
            max_nfev=10,
            ftol=0.0002,
        )
        if not np.isfinite(r.x).all() or r.status < 0:
            raise ValueError("Failed neutral alignment")
        logs.append(
            dict(
                start=x.tolist(),
                end=r.x.tolist(),
                cost=float(r.cost),
                sites=len(pts),
                outline=len(line),
                chin=nj,
                evaluations=r.nfev,
                status=r.status,
            )
        )
        x = r.x
    return x, logs
