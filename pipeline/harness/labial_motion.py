"""Triangulate the corners of a visible mouth and initialize lip travel.

Each observation is a fixed calibrated lens with a registered photo crop.
All distances below are in millimetres. This guides a separate, contact-
limited solve. It has no access to the blind expression bearings.
"""

import numpy as np
import cv2
from scipy.optimize import least_squares
from base import ramp


class Outline:
    def __init__(self, shot, evidence):
        self.shot = shot
        self.step = shot.plane.step
        if getattr(shot, "split", "fit") != "fit":
            raise ValueError("Reserved view in fitting")
        mask = evidence.likely
        n, a, boxes, _ = cv2.connectedComponentsWithStats(mask.astype("B"))
        if n < 2:
            raise ValueError("No visible opening")
        c = 1 + int(np.argmax(boxes[1:, 4]))
        y, x = np.where(a == c)
        self.x = x * self.step
        self.y = y * self.step
        self.h = np.percentile(self.y, 99.5) - np.percentile(self.y, 0.5)
        self.w = np.percentile(self.x, 99.5) - np.percentile(self.x, 0.5)
        if min(self.w, self.h) < 0.8:
            raise ValueError("Unresolved aperture")
        self.quality = evidence.split_dice
        self.side = (
            np.sign(shot.camera.R[2, 0]) if abs(shot.camera.R[2, 0]) > 0.15 else 0
        )
        self.primary = shot.bearing == "front"
        self.profile = shot.profile != 0

    def edge(self, sign):
        t = np.percentile(sign * self.x, 99.78)
        j = np.median(self.y[t - sign * self.x <= 1.3])
        return np.array([t * sign, j])

    def pos(self, v):
        return (
            self.shot.plane.uv(self.shot.camera.project(np.atleast_2d(v))[:, :2])
            * self.step
        )

    def target_y(self, p):
        x, y = p.T
        result = []
        for j, k in enumerate(x):
            sample = abs(self.x - k) < 0.7
            if sample.sum() < 15:
                result.append(np.nan)
                continue
            result.append(
                np.percentile(
                    self.y[sample], 2.0 if j < 12 else 50.0 if j == 12 else 98.0
                )
            )
        return np.array(result)

    def at(self, sign):
        if self.profile:
            return -self.shot.profile
        return sign


def estimate(f, b, v, shots):
    out = []
    if (
        sum(s.primary for s in shots) != 1
        or not any(s.profile for s in shots)
        or np.shape(b) != (2, 11, 20)
    ):
        raise ValueError("Need a front, profile and corresponding lip rings")
    front = next(s for s in shots if s.primary)
    p = f.L @ v
    for side, sign in enumerate([-1.0, 1.0]):
        current = p[b[side, 2, 12]]
        opt = [s for s in shots if s.primary or s.side == sign]
        candidates = [
            (s, s.edge(s.at(sign)), 0.86 if s.profile else 1.0 if s.primary else 0.62)
            for s in opt
        ]

        def energy(x):
            return np.concatenate(
                [
                    *((s.pos(x)[0] - point) * w for s, point, w in candidates),
                    (x - current) * [0.5, 0.42, 0.24],
                ]
            )

        res = least_squares(energy, current, loss="soft_l1", f_scale=3.0)
        out.append(res.x - current)
    d = np.array(out)
    # Share depth across corners. Keep some asymmetry when both profiles exist.
    confidence = np.array(
        [
            max([0.26] + [s.quality for s in shots if s.side == sign and s.profile])
            for sign in [-1, 1]
        ]
    )
    shared = np.sum(d[:, 2] * confidence) / np.sum(confidence)
    d[:, 2] = d[:, 2] * 0.31 + shared * 0.69
    return d, front


def projectlip(
    f,
    b,
    v,
    shots,
    *,
    pull=0.94,
    full=0.0,
    press=1.36,
    y_prior=0.5,
    opening=0.79,
    width=0.92,
    prior_shape=None,
    side=0.84
):
    d, front = estimate(f, b, v, shots)
    p = f.L @ v
    c = p[b[:, 2, 12]] - f.seam
    span = np.mean(np.abs(c[:, 0]))
    if not 10.0 < span < 51.0:
        raise ValueError("Check seam location and model units")
    x, y, z = (v - f.seam).T
    area = (
        ramp(58, span * 0.94, abs(x))
        * ramp(-77, -27, z)
        * ramp(29, 12, y)
        * ramp(-49, -21, y)
    )
    a = ramp(0, span, abs(x))
    az = np.clip(abs(x) / span, 0, 1.12)
    fraction = ramp(1.48, 2.95, front.w / front.h)
    d[:, 2] *= pull * (0.9 + 0.1 * fraction)
    rear = d[(x >= 0).astype(int)]
    dy = rear[:, 1] * a
    back = -press * np.maximum(0.0, 1.0 - a)
    move = np.c_[width * rear[:, 0] * a, dy, back + rear[:, 2] * az**1.57]
    # Pull on lining and outer lip together through the gross warp.
    goal = area[:, None] * move
    if prior_shape is not None:
        if prior_shape.shape != v.shape or not np.isfinite(prior_shape).all():
            raise ValueError("Check original lining pose")
        # Use a narrower support when a second solve will trace the silhouette.
        # The previous soft tissue pose acts as a prior as the mandible drops.
        area = (
            ramp(54, span * 0.92, abs(x))
            * ramp(-55, -21, z)
            * ramp(21, 5, y)
            * ramp(-40, -23, y)
        )
        d[:, 2] *= (1.62 - 0.6 * fraction) / (0.9 + 0.1 * fraction)
        rear = d[(x >= 0).astype(int)]
        back = back + ramp(-2.0, -19.0, y) * ramp(23, 9, abs(x)) * 3.6
        move = np.c_[
            width * rear[:, 0] * a, dy, back + rear[:, 2] * az**1.57 * ramp(-43, -14, y)
        ]
        goal = area[:, None] * move
        goal += (
            fraction
            * (prior_shape - v)
            * ramp(-72.0, -28.0, z)[:, None]
            * ramp(59.0, 28.0, abs(x))[:, None]
            * ramp(-60.0, -36.0, y)[:, None]
        )
    guides = np.zeros_like(goal)
    count = np.zeros(len(goal))
    for s, sign in enumerate([-1.0, 1.0]):
        frontpoints = p[b[s, 2]]
        current = front.pos(frontpoints)
        ep = front.edge(sign)
        proposed = frontpoints + goal[b[s, 2]]
        obs = front.pos(proposed)
        xt = (current[:, 0] - current[0, 0]) / (current[12, 0] - current[0, 0])
        xtp = xt * (ep[0] - current[0, 0]) + current[0, 0]
        obs[:, 0] = xtp * 0.92 + obs[:, 0] * 0.08
        desired = front.target_y(obs)
        re = obs[:, 1] - desired
        y0 = np.where(np.isfinite(re), re, 0.0)
        total = np.where(np.isfinite(re), 1.0, 0.0)
        signal = y0.copy()
        for view in shots:
            if view.primary or view.side != sign:
                continue
            pos = view.pos(proposed)
            expected = view.target_y(pos)
            diff = pos[:, 1] - expected
            weights = np.where(
                np.isfinite(diff), side * (0.83 if view.profile else 0.45), 0.0
            )
            weights *= ramp(0.12, 0.45, xt) if view.profile else 1.0
            signal += np.nan_to_num(diff) * weights
            total += weights
        delta = np.clip(signal / np.maximum(0.3, total), -5, 5)
        # A geometric lip extremum is not always collinear with the material wet border.
        delta *= opening
        if prior_shape is not None:
            delta += (
                np.clip(xt * 3.0, 0.0, 1.0)
                * np.clip((1.0 - xt) * 4.0, 0.0, 1.0)
                * (np.arange(20) > 12)
                * 3.0
                * fraction
            )
            delta += (np.arange(20) < 12) * fraction * xt * 2.35
        delta += -goal[b[s, 2], 1] * y_prior
        a1 = ramp(0.0, 0.68, xt)
        for r, weight in enumerate(
            [0.8, 0.98, 1.0, 1.0, 0.93, 0.77, 0.55, 0.39, 0.27, 0.15, 0.05]
            if prior_shape is not None
            else [0.87, 0.98, 1.0, 1.0, 0.96, 0.89, 0.73, 0.60, 0.44, 0.28, 0.12]
        ):
            idx = b[s, r]
            correction = goal[idx].copy()
            correction[:, 1] += delta * weight
            correction[:, 0] += (
                np.clip((xtp - front.pos(proposed)[:, 0]), -3.0, 3.0) * weight
            )
            if full:
                # Positive outwards in an oral frame. Taper around the corner.
                u = np.clip((r - 2.0) / 6.0, 0.0, 1.0)
                bulge = full * np.sin(np.pi * u) * (1.0 - 0.78 * a1)
                correction[:, 2] += bulge
                correction[:, 0] += sign * 0.34 * bulge * a1
            np.add.at(guides, idx, correction)
            np.add.at(count, idx, 1.0)

    live = count > 0
    goal[live] = guides[live] / count[live, None]
    return goal
