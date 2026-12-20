"""Calibrate another sensor against the already committed visual hull.

The range prior and the image never move. Optimise one eight-parameter
camera against the measured overlap, the silhouette of the old surface
and the envelope reachable behind all prior cameras. Compare poses using
the same world points. A new sensor can have a different field of view.
"""

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from base import unit, ramp
from raster import interp
from .accumulate import seek, lock
from .registration import anchors, bilinear, distance
from .section import raster_camera, Portrait


def _sample(camera, step):
    # The first sample is centred on pixel zero, like a[::step, ::step].
    return camera.resample(1 / step, origin=(0.5 * (1 / step - 1),) * 2)


class _Registration:
    """Linearise silhouettes at each new pose, then move them as a rigid unit."""

    def __init__(self, f, mesh, start, domain, n, z, span, history, *, step=9):
        self.f = f
        self.span = span
        self.history = history
        self.step = step
        self.mesh = mesh
        self.v = f.unproject(mesh[0])
        self.start = start
        self.origin = np.array(domain.shape[::-1]) * 0.5
        self.axis = start.unproject(np.r_[self.origin, start.offset[2]])
        self.s = start.scale * span
        self.scale = self.s / step
        self.z = z[::step, ::step].copy()
        self.target = domain[::step, ::step].copy()
        self.outline = distance(self.target)

        def smooth(a):
            return cv2.GaussianBlur(np.float32(a), (0, 0), 1.25)

        self.normal = unit(smooth(n[::step, ::step]))
        self.mean = smooth(self.z * self.target) / np.maximum(0.001, smooth(self.target))

        # Same tracking points for all iterations. Their projections can move
        # but their identities cannot switch to newly visible geometry.
        pts, m, idx = anchors(f, *mesh, start, domain.shape, step)
        st = start.project(pts)
        keep = (
            (idx % 7 != 0)
            & (m @ start.R[2] > 0.18)
            & (bilinear(distance(domain), st[:, :2]) > span * start.scale * 0.025)
        )
        self.fixed = pts[keep][::3], m[keep][::3]
        self.local = unit(cv2.GaussianBlur(np.float32(n), (0, 0), max(1.0, step * 0.35)))
        self.height = cv2.GaussianBlur(np.float32(z), (0, 0), max(1.0, step * 0.35))

    def camera(self, x):
        start = self.start
        rot = Rotation.from_rotvec(x[:3]).as_matrix() @ start.R
        scale = start.scale * np.exp(x[3])
        off = (
            np.r_[self.origin, start.offset[2]]
            + x[4:7] * [self.s, self.s, self.span]
            - (rot @ self.axis) * [scale, -scale, 1.0]
        )
        return Portrait(rot, scale, off, self.origin, x[7] / self.span)

    def inputs(self, x):
        cam = self.camera(x)
        shape = self.target.shape
        step = self.step
        down = _sample(cam, step)
        q, t, codes = self.mesh
        hit, bc, d = raster_camera(down, down.project(self.v), t, *shape[::-1])
        used = hit >= 0
        # The best case support for new material behind earlier silhouettes.
        iy, ix = np.nonzero(~used & (self.outline > -0.32 * self.scale))
        desired = np.where(self.target[iy, ix], self.z[iy, ix], cam.offset[2])
        dz = seek(
            cam,
            np.c_[ix, iy] * step,
            desired,
            self.history,
            -self.span * 1.6,
            self.span * 1.6,
            shrink=1,
            margin=0.5,
            stride=self.span * 0.015,
            iterations=0,
        )
        valid = np.isfinite(dz)
        depth = d.copy()
        visual = used.copy()
        visual[iy, ix] = valid
        depth[iy[valid], ix[valid]] = desired[valid] + dz[valid]
        hull = distance(visual)
        # Differentiate the projected hull by moving the nearest 3D boundary.
        extrude = np.zeros_like(visual)
        extrude[1:, :] |= visual[1:, :] & ~visual[:-1, :]
        extrude[:-1, :] |= visual[:-1, :] & ~visual[1:, :]
        extrude[:, 1:] |= visual[:, 1:] & ~visual[:, :-1]
        extrude[:, :-1] |= visual[:, :-1] & ~visual[:, 1:]
        if not extrude.any():
            return None
        near = ndi.distance_transform_edt(~extrude, return_distances=False, return_indices=True)
        s = self.scale
        req = self.target & (hull < 0.16 * s)
        iy, ix = near[:, req]
        move = down.unproject(np.c_[ix, iy, depth[iy, ix]])
        uv = np.argwhere(req)[:, ::-1]
        # At a new pose, query this frozen hull at the target minus
        # the motion of the nearest actual boundary point.
        dest = uv + np.c_[ix, iy]
        # All old points must remain inside the new outline.
        mask = used & (self.outline < 0.15 * s) & (self.outline > -0.38 * s)
        iy, ix = np.nonzero(mask)
        old = down.unproject(np.c_[ix, iy, d[iy, ix]])
        # Normal and range ties independent of the contour fit.
        shared = used & self.target & (self.outline > 0.03 * s) & ((hit % 7) != 0)
        iy, ix = np.nonzero(shared)
        normal = (
            unit(
                (interp(codes, t, hit[shared], bc[shared]) - 127.5)
                / np.float32([-127.5, 127.5, 127.5])
            )
            @ self.f.R
        )
        sim = normal @ cam.R.T
        ok = (
            (np.arange(len(normal)) % 3 == 0)
            & (sim[:, 2] > 0.18)
            & (np.sum(sim * self.normal[shared], axis=1) > 0.73)
        )
        conf = ramp(0.015, 0.16, self.outline[shared][ok] / s)
        obs = down.unproject(np.c_[ix, iy, d[shared]][ok])
        return (dest, move, hull, old, obs, normal[ok], conf)

    def fit(self, pin, *, runs=4):
        x = np.zeros(8)
        x[-1] = 0.042
        s = self.scale
        for _ in range(runs):
            data = self.inputs(x)
            if data is None or len(data[4]) < 8:
                return None
            dest, move, hull, old, obs, n, conf = data

            def terms(y):
                cam = self.camera(y)
                pred = cam.project(move)[:, :2] / self.step
                miss = bilinear(hull, dest - pred) / s
                source = cam.project(old)[:, :2] / self.step
                extra = bilinear(self.outline, source) / s
                q = cam.project(obs)
                uv = q[:, :2] / self.step
                err = n @ cam.R.T - bilinear(self.normal, uv)
                delta = (q[:, 2] - bilinear(self.mean, uv)) / self.span
                anchor, orientation = self.fixed
                p = cam.project(anchor)
                xy = p[:, :2]
                angle = orientation @ cam.R.T - bilinear(self.local, xy)
                dz = (p[:, 2] - bilinear(self.height, xy)) / self.span
                e = np.sum((angle / 0.26) ** 2, axis=1) + (dz / 0.14) ** 2
                tie = np.sqrt(e + 0.025) * pin
                prior = y / np.r_[0.16, 0.16, 0.12, 0.1, 0.24, 0.24, 0.16, 0.09]
                # Penalise unsupported pixels more than an existing
                # projection extending past a crop. Both remain errors.
                return np.concatenate(
                    [
                        tie,
                        4.0 * np.minimum(0.0, miss - 0.005) / 0.05,
                        0.4 * np.minimum(0.0, extra) / 0.05,
                        0.92 * (err * conf[:, None] / 0.26).ravel(),
                        0.96 * conf * delta / 0.15,
                        prior * 0.34 * np.sqrt(len(n)) * 0.14,
                    ]
                )

            lo = np.r_[[-0.22] * 3, -0.17, -0.28, -0.28, -0.33, 0.0]
            hi = np.r_[[0.22] * 3, 0.17, 0.28, 0.28, 0.33, 0.15]
            fit = least_squares(
                terms,
                x,
                bounds=(lo, hi),
                loss="soft_l1",
                f_scale=0.75,
                x_scale="jac",
                max_nfev=18,
                ftol=0.00002,
            )
            x = fit.x
        return self.camera(x)


def _coverage(f, mesh, cam, domain, z, span, history, step):
    hits = domain[::step, ::step]
    cells = _sample(cam, step)
    q, t, codes = mesh
    hit, bar, d = raster_camera(cells, cells.project(f.unproject(q)), t, *hits.shape[::-1])
    y, x = np.nonzero(hits & (hit < 0))
    y *= step
    x *= step
    delta = seek(
        cam,
        np.c_[x, y],
        z[y, x],
        history,
        -span * 0.7,
        span * 0.7,
        shrink=1,
        margin=0.5,
        stride=span * 0.004,
    )
    return dict(
        sampled=int(hits.sum()),
        unreachable=int(np.sum(~np.isfinite(delta))),
        outside=int((~hits & (hit >= 0)).sum()),
    )


def improves(original, proposed):
    """No change in a tie. A lower total cannot excuse a new coverage loss."""
    return (
        proposed["error"] < original["error"]
        and proposed["unreachable"] <= original["unreachable"]
        and proposed["outside"] <= original["outside"]
    )


def refine(f, mesh, views, start, domain, n, z, span, *, passes=(0.0, 1.0, 2.0, 4.0)):
    """Select a finite camera only when overlap and outline support agree.

    The fold reserved by registration.align is not used in the camera
    optimisation. We use it for model selection, not as a final test.
    """
    if span <= 0 or not domain.any() or not np.isfinite(z[domain]).all():
        raise ValueError("A calibrated range field is required")
    grid = max(1, round(max(domain.shape) / 300))
    step = max(1, (grid + 1) // 2)
    history = lock(f, mesh, views)
    pts, m, idx = anchors(f, *mesh, start, domain.shape, step)
    st = start.project(pts)
    keep = (
        (idx % 7 == 0)
        & (m @ start.R[2] > 0.18)
        & (bilinear(distance(domain), st[:, :2]) > span * start.scale * 0.025)
    )
    pts = pts[keep]
    m = m[keep]
    if len(pts) < 8:
        return start, dict(reason="Insufficient common points", pairs=len(pts))

    def score(cam):
        q = cam.project(pts)
        measured = unit(bilinear(n, q[:, :2]))
        valid = bilinear(domain.astype("f"), q[:, :2]) > 0.5
        chord = np.linalg.norm(m @ cam.R.T - measured, axis=1)
        dz = abs(q[:, 2] - bilinear(z, q[:, :2]))
        error = np.hypot(chord / 0.26, dz / (span * 0.14))
        combined = float(np.mean(np.where(valid, np.minimum(error, 3.0), 3.0)))
        return dict(
            error=combined,
            pairs=len(m),
            angle=float(np.median(np.rad2deg(2 * np.arcsin(np.clip(chord / 2.0, 0, 1.0))))),
            depth=float(np.median(dz)),
            **_coverage(f, mesh, cam, domain, z, span, history, step),
        )

    initial = score(start)
    chosen = start
    trial = _Registration(f, mesh, start, domain, n, z, span, history, step=grid)
    records = []
    best = None

    def order(row):
        return (
            max(
                (row["unreachable"] + 1) / (initial["unreachable"] + 1),
                (row["outside"] + 1) / (initial["outside"] + 1),
            ),
            row["error"],
        )

    for penalty in passes:
        cam = trial.fit(penalty)
        if cam is None:
            continue
        row = score(cam)
        row.update(anchorWeight=penalty, camera=cam.record(), eligible=improves(initial, row))
        records.append(row)
        if row["eligible"] and (best is None or order(row) < order(best)):
            chosen, best = cam, row
    return chosen, dict(
        step=step,
        fitStep=grid,
        parallel=start.record(),
        initial=initial,
        trials=records,
        selected=best["anchorWeight"] if best else None,
    )
