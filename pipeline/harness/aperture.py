"""Use observed apertures to constrain the wet margin and its occluding skin.

Linearize signed distance in the calibrated cameras about the current
subdivision limit surface. A side profile supplies a further one-sided bound
on the depth of the corner. No separate registration during the fit.
"""

import numpy as np
import cv2
from scipy import sparse
from scipy.ndimage import map_coordinates
from harness.silhouette_motion import studio_edge
from harness.lid_motion import Planes


class Cone:
    def __init__(self, shot, hole):
        if getattr(shot, "split", "fit") != "fit":
            raise ValueError("No reserved data in the fit")
        if not hole.likely.any() or hole.likely.all():
            raise ValueError("Need both sides of the margin")
        self.shot = shot
        a = hole.likely.copy()
        self.profile = shot.profile
        self.side = (
            np.sign(shot.camera.R[2, 0]) if abs(shot.camera.R[2, 0]) > 0.15 else 0
        )
        self.front = shot.bearing == "front"
        s = shot.plane.step
        a = cv2.morphologyEx(a.astype("B"), cv2.MORPH_CLOSE, np.ones((7, 7), "B"))
        n, u, stats, _ = cv2.connectedComponentsWithStats(a)
        if n < 2:
            raise ValueError("Missing margin")
        a = u == 1 + np.argmax(stats[1:, 4])
        self.wet = self.level(a, s)
        if self.profile:
            w, h = shot.plane.size
            border = studio_edge(shot.rgb[:, :: self.profile], (0, 0, w, h))
            ext = np.arange(w)[None, :] >= border[:, None] + 0.25 / s
            tail = np.cumsum(a[:, :: self.profile], axis=1) > 0
            self.lateral = self.level(tail[:, :: self.profile], s)
            a |= ext[:, :: self.profile]
        self.block = self.level(a, s)

    def level(self, mask, s):
        def dt(q):
            return cv2.distanceTransform(
                q.astype("B"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )

        sdf = (dt(mask) - dt(~mask)) * s
        g = cv2.GaussianBlur(sdf, (0, 0), 0.57 / s)
        return np.stack([g, *np.gradient(g, s)[::-1]])

    def sample(self, data, p):
        shot = self.shot
        jac = shot.camera.differential(p) * shot.plane.pitch
        xy = shot.plane.uv(shot.camera.project(p)[:, :2])
        v, gx, gy = [
            map_coordinates(e, xy.T[::-1], order=1, mode="constant", cval=0.0)
            for e in data
        ]
        grad = np.einsum("ni,nij->nj", np.c_[gx, gy], jac)
        return v, grad


def aperture_planes(f, i, guard, ds, cones, b, lining_ids, *, gain=1.0, refine=False):
    """Inequalities for exterior visibility and targets for the wet border."""
    margin = 0.31 if refine else 0.55
    rows = []
    goals = []
    v = guard.v[i]
    live = guard.mobile
    base = f.L[:, live]
    p = f.L @ (v + ds[i])
    # Free space in front of exposed mouth materials
    xyz = p - f.seam
    row = np.full(len(p), 16.0)
    row[lining_ids] = -1.0
    row[b] = np.arange(11)[None, :, None]
    x, y, z = xyz.T
    select = (
        (row >= 2) & live & (abs(x) < 58.0) & (y > -40.0) & (y < 27.0) & (z > -62.0)
    )
    for cone in cones:
        side = cone.side
        visible = select.copy()
        if side:
            visible &= side * x > -0.8
        wet = (row == 2) & visible
        dry = (row >= 3) & visible
        if not cone.profile:
            dry &= row <= 10.0
        if not np.any(wet):
            raise ValueError("Missing visible border")
        width = np.percentile(abs(x[wet]), 98)
        lateral = visible & (
            side * x > (max(11.0, width * 0.65) if refine else max(12.0, width * 0.68))
        )
        for rms, sub in [(False, dry), (True, wet)] + (
            [(2, lateral)] if cone.profile else []
        ):
            ii = np.flatnonzero(sub)
            value, J = cone.sample(
                cone.lateral if rms == 2 else cone.wet if rms else cone.block, p[ii]
            )
            scale = np.linalg.norm(J, axis=1)
            trust = (
                (5.0 if rms else 2.8)
                if cone.profile
                else (6.6 if rms else 3.2) if cone.front else (3.4 if rms else 1.8)
            )
            if refine:
                trust = (
                    (9.0 if rms else 4.0)
                    if cone.profile
                    else (10.0 if rms else 5.2) if cone.front else (3.2 if rms else 2.4)
                )
            # Ignore distant or weakly constrained surface parts.
            use = (scale > 0.32) & (abs(value) < 12.0)
            if rms == 2:
                trust = 10.0 if refine else 8.0
                use &= value > 0.15
                value -= 0.15
            elif not rms:
                use &= value > margin
                value -= margin
            elif cone.profile:
                use &= side * x[ii] > np.max(abs(x[wet])) * 0.48
            elif side:
                use &= side * x[ii] > 2.0
            ids = ii[use]
            if not len(ids):
                continue
            R = Planes(live.sum()).matrix(base[ids], J[use])
            factor = gain * trust
            move = R @ ds[i, live].ravel() - np.clip(value[use], -4.1, 4.1)
            rows.append(R * factor)
            goals.append(move * factor)
    if not rows:
        raise ValueError("No reliable margin observations")
    return sparse.vstack(rows, format="csr"), np.concatenate(goals)
