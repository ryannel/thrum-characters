"""Trace anatomically anchored lines in an observation, with local normal and contrast support."""

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import cv2
from base import unit
from raster import sample
from harness.cranial import LIP, EYE


def track(score, stiff=0.31, span=4):
    """Minimum-cost continuous path through an ordered strip with no start location prior."""
    n, m = score.shape
    if n == 0 or m == 0 or not np.isfinite(score).all():
        raise ValueError("Invalid trace")
    offset = np.arange(-span, span + 1)
    cost = stiff * offset**2
    grid = np.clip(np.arange(m)[:, None] + offset, 0, m - 1)
    back = np.empty((n, m), int)
    state = -score[0].copy()
    for i in range(1, n):
        transitions = state[grid] + cost
        k = np.argmin(transitions, axis=1)
        back[i] = grid[np.arange(m), k]
        state = transitions[np.arange(m), k] - score[i]
    path = np.empty(n, int)
    path[-1] = np.argmin(state)
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def arc(points, step):
    scale = np.linalg.norm(np.diff(points, axis=0), axis=1)
    u = np.r_[0.0, np.cumsum(scale)]
    if u[-1] < step or np.min(scale) < 1.0e-6:
        raise ValueError("Collapsed curve")
    return CubicSpline(u, points, bc_type="natural")(
        np.linspace(0, u[-1], 1 + int(np.ceil(u[-1] / step)))
    )


@dataclass
class Trace:
    xy: np.ndarray
    support: np.ndarray

    def locate(self, pts, limit):
        # Continuous signed distance to the closer of the two incident line segments.
        x = self.xy
        d, j = cKDTree(x).query(pts, distance_upper_bound=limit)
        use = d < limit
        if not use.any():
            return np.flatnonzero(use), np.zeros(0), np.zeros(0), np.zeros(0)
        a = np.clip(j[use, None] + np.array([-1, 0]), 0, len(x) - 2)
        r = x[a + 1] - x[a]
        p = pts[use, None] - x[a]
        t = np.clip(np.sum(p * r, 2) / np.maximum(np.sum(r * r, 2), 1.0e-9), 0.0, 1.0)
        delta = p - t[:, :, None] * r
        length = np.linalg.norm(delta, axis=2)
        pick = (np.arange(len(a)), np.argmin(length, axis=1))
        sign = np.sign(r[:, :, 0] * p[:, :, 1] - r[:, :, 1] * p[:, :, 0])
        distance = length[pick] * np.where(sign[pick] < 0.0, -1.0, 1.0)
        u = (a[pick] + t[pick]) / (len(x) - 1)
        confidence = np.interp(u, np.linspace(0, 1, len(x)), self.support)
        return np.flatnonzero(use), distance, u, confidence


class Tracer:
    def __init__(self, rgb, normal, mp):
        if len(mp) < 468:
            raise ValueError("No matching front landmarks")
        self.mp = mp[:, :2]
        self.scale = np.array(rgb.shape[:2][::-1]) / np.array(normal.shape[:2][::-1])
        self.normal = normal.astype("f")
        rgb = rgb.astype("f")
        self.luma = np.log(
            0.28 * rgb[:, :, 0] + 0.59 * rgb[:, :, 1] + 0.13 * rgb[:, :, 2] + 18.0
        )
        self.red = np.log(rgb[:, :, 0] + 12.0) - np.log(rgb[:, :, 1] + 12.0)
        self.width = 0.5 * (
            np.linalg.norm(self.mp[33] - self.mp[133])
            + np.linalg.norm(self.mp[263] - self.mp[362])
        )
        if self.width < 18.0:
            raise ValueError("Face too small for eyelid traces")
        self.unit = self.width / 64.0

    def native(self, x):
        return (x + 0.5) * self.scale - 0.5

    def trace(self, points, radius, mode, regular=0.12, stiff=0.11):
        u = self.unit
        path = arc(points, 0.43 * u)
        tang = unit(np.gradient(path, axis=0))
        dr = np.column_stack([-tang[:, 1], tang[:, 0]])
        n = int(np.ceil(radius / 0.23))
        off = np.linspace(-radius, radius, 2 * n + 1)
        X = path[:, None, :] + dr[:, None, :] * off[None, :, None] * u
        U = u * dr[:, None, :]

        def gather(image, step=0.0):
            return sample(image, self.native(X + U * step), cv2.INTER_CUBIC)

        def slopes(step):
            n = sample(self.normal, X + U * step)
            return (
                -dr[:, None, 0] * n[:, :, 0] + dr[:, None, 1] * n[:, :, 1]
            ) / np.maximum(0.55, n[:, :, 2])

        def curvature(h):
            return np.clip(slopes(h) - slopes(-h), -0.91, 0.91)

        def dark(h):
            return np.clip(
                0.5 * (gather(self.luma, h) + gather(self.luma, -h))
                - gather(self.luma),
                -0.38,
                0.38,
            )

        if mode in ("upper", "lower"):
            # Trace the change in lip chroma only as a boundary. Never convert colour to height.
            sign = 1.0 if mode == "upper" else -1.0
            edge = sign * (gather(self.red, 1.9) - gather(self.red, -1.9))
            raw = 2.2 * edge - 0.44 * curvature(1.7) - 0.16 * curvature(3.0)
        elif mode == "seam":
            raw = 0.83 * dark(1.7) + 0.75 * dark(3.2) + 0.57 * curvature(1.5)
        elif mode == "notch":
            raw = (
                0.94 * dark(1.1)
                + 0.72 * dark(2.1)
                + 0.96 * curvature(1.15)
                + 0.25 * curvature(2.8)
            )
        elif mode == "shallow":
            raw = (
                0.76 * dark(1.6)
                + 0.76 * dark(3.3)
                + 0.77 * curvature(1.8)
                + 0.38 * curvature(3.0)
            )
        else:
            raise ValueError("Unknown observation type")
        raw = gaussian_filter1d(raw, 2.4, axis=0)
        score = raw - regular * (off[None] / radius) ** 2
        k = track(score, stiff=stiff)
        conf = raw[np.arange(len(k)), k]
        smooth = gaussian_filter1d(off[k], 3.7)
        line = path + dr * smooth[:, None] * u
        strength = gaussian_filter1d(conf, 5.6)
        return Trace(line, strength)

    def orbital(self, side):
        top, bottom, pupil = EYE[side]
        A, B = self.mp[top[0]], self.mp[top[-1]]
        length = np.linalg.norm(B - A)

        # The path goes from inner to outer canthus.
        def controls(t, height):
            return (
                A[None, :]
                + t[:, None] * (B - A)
                + np.c_[np.zeros(len(t)), length * height]
            )

        k = np.linspace(-0.11, 1.205, 16)
        arch = np.linalg.norm(self.mp[bottom[4]] - self.mp[top[4]]) / length
        rise = np.clip(0.24 + 0.54 * arch, 0.32, 0.49)
        upper = controls(k, -rise * (1.0 - ((k - 0.552) / 0.742) ** 2))
        k = np.linspace(0.029, 1.085, 14)
        lower = controls(k, 0.162 + 0.158 * np.sin((k - 0.022) * 1.954))
        a = self.trace(upper, 5.6, "notch", regular=0.22, stiff=0.17)
        b = self.trace(lower, 4.7, "shallow", regular=0.095, stiff=0.135)
        return a, b

    def mouth(self):
        def match(k):
            return np.r_[self.mp[LIP[0][k][::-1]], self.mp[LIP[1][k][1:]]]

        x = match(0)
        y = match(1)
        z = 0.5 * (match(2) + match(3))
        return dict(
            upper=self.trace(x, 5.9, "upper", regular=0.255),
            lower=self.trace(y, 5.9, "lower", regular=0.315),
            seam=self.trace(z, 4.7, "seam", regular=0.19),
        )

    def cheek(self, side):
        sign = 1 if side else -1
        a = self.mp[[98, 327][side]]
        b = self.mp[[61, 291][side]]
        w = self.width
        # Corner dimple follows a broad arc between ala and modiolus.
        guess = np.stack(
            [
                a + [sign * w * 0.07, -0.04 * w],
                0.52 * a + 0.48 * b + [sign * 0.228 * w, -0.044 * w],
                b + [sign * 0.27 * w, -0.19 * w],
                b + [sign * 0.233 * w, -0.037 * w],
                b + [sign * 0.181 * w, 0.246 * w],
            ]
        )
        return self.trace(guess, 7.0, "shallow", regular=0.096, stiff=0.19)

    def run(self):
        paths = self.mouth()
        for k, name in enumerate(["Right", "Left"]):
            paths[name + "lid"], paths[name + "lower"] = self.orbital(k)
            paths[name + "fold"] = self.cheek(k)
        return paths
