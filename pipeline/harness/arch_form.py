"""Fit anterior crown proportions and depth to multiple views, in millimetres.

The entire paired upper/lower rest dentition is edited once. No photograph
changes a bone length, a hinge or an individual tooth during animation.
"""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from harness.stage import invert, apply
from harness.silhouette_motion import studio_edge
import cv2


def crown_span(rgb, warp, origin, pitch, incisal, offset=0.0):
    """Prominent bilateral enamel valleys. Return nothing on uninformative data."""
    if pitch <= 0 or not np.isfinite(pitch) or not np.isfinite(incisal):
        raise ValueError("Check scale")
    x = np.arange(-145, 146) * 0.1
    y = incisal - np.arange(6, 54) * 0.1
    uv = np.stack(np.meshgrid(x + offset, y), axis=2) / pitch + origin
    samples = apply(invert(warp), uv.reshape(-1, 2)).reshape(uv.shape)
    if np.any((samples < 0) | (samples > np.array(rgb.shape[1::-1]) - 1)):
        raise ValueError("Incomplete incisors")
    c = cv2.remap(rgb, samples.astype("f"), None, cv2.INTER_CUBIC).astype(float)
    g = c[:, :, 1]
    valley = gaussian_filter1d(g, 4.0, axis=1) - gaussian_filter1d(g, 1.0, axis=1)
    strength = np.mean(np.clip(valley, -8.0, 18.0), 0)

    def pick(mid, radius):
        score = strength - 1.6 * ((x - mid) / radius) ** 2
        i = int(np.argmax(np.where(abs(x - mid) < radius, score, -1e6)))
        return x[i], strength[i], np.mean(valley[:, i] > 2.0)

    m = pick(0.0, 2.9)
    l = pick(m[0] - 8.4, 2.1)
    r = pick(m[0] + 8.4, 2.1)
    region = (x > l[0]) & (x < r[0])
    valid = (g > 76) & (g > 0.71 * c[:, :, 0])
    if (
        valid[:, region].mean() < 0.72
        or min(z[1] for z in [l, m, r]) < 2.1
        or min(z[2] for z in [l, m, r]) < 0.31
        or abs(l[0] + r[0] - 2 * m[0]) > 1.65
    ):
        return None
    return dict(
        width=float((r[0] - l[0]) * 0.5),
        edges=[float(z[0] + offset) for z in [l, m, r]],
        coverage=float(valid[:, region].mean()),
        quality=[float(z[1]) for z in [l, m, r]],
    )


def profile_depth(image, warp, lens, pitch, seam, tip, crowns, reverse=False):
    """Measure exposed enamel against a plain backdrop, skipping occluded edges."""
    if pitch <= 0 or not np.isfinite(pitch):
        raise ValueError("Check scale")
    live = cv2.warpAffine(image, warp, tuple(lens.size))

    def xy(x):
        uv = lens.project(x)[..., :2]
        if reverse:
            uv[..., 0] = lens.size[0] - 1 - uv[..., 0]
        return uv

    if reverse:
        live = live[:, ::-1].copy()
    center = xy(seam)
    nose = xy(tip)
    box = (
        np.r_[
            center + [-50.0 / pitch, -12.0 / pitch],
            nose[0] + 16.0 / pitch,
            center[1] + 13.0 / pitch,
        ]
        .round()
        .astype(int)
    )
    edge = studio_edge(live, box)
    rows = box[1] + np.arange(len(edge))
    c = (edge - center[0]) * pitch
    h = (rows - center[1]) * pitch
    xx = np.nan_to_num(edge).round().astype(int)[:, None] - np.arange(4, 11)
    r, g, b = np.median(live[rows[:, None], xx.clip(0, live.shape[1] - 1)], axis=1).T
    white = (g > 85) & (g > 0.87 * r) & (b > 0.7 * r) & (r > b + 4.0)
    good = white & np.isfinite(c) & (h > -6.5) & (h < 5.2) & (c > -23.0) & (c < 4.0)
    jumps = np.flatnonzero(np.diff(np.r_[0, good, 0].astype(int)))
    if not len(jumps):
        return None
    i, j = max(jumps.reshape(-1, 2), key=lambda run: run[1] - run[0])
    if (j - i) * pitch < 2.4:
        return None
    depth = float(np.percentile(c[i:j], 75))
    if np.ptp(c[i:j]) > 4.5:
        return None

    def leading(x):
        return np.percentile((xy(x)[:, 0] - center[0]) * pitch, 99.5)

    before = leading(crowns)
    sensitivity = leading(crowns + [0, 0, 1.0]) - before
    if sensitivity < 0.8:
        raise ValueError("View is not lateral")
    return dict(
        start=float(h[i]),
        end=float(h[j - 1]),
        depth=depth,
        before=float(before),
        advance=float((depth - before) / sensitivity),
        coverage=float((j - i) * pitch),
    )


@dataclass(frozen=True)
class ArchFit:
    origin: tuple
    advance: float
    spread: float
    length: float
    angle: float
    vertical: float = 0.0
    depth_scale: float = 0.15

    def change(self, points):
        x = np.asarray(points, dtype=float)
        pars = np.array(
            [
                *self.origin,
                self.advance,
                self.spread,
                self.length,
                self.angle,
                self.vertical,
                self.depth_scale,
            ]
        )
        if (
            x.ndim != 2
            or x.shape[1] != 3
            or not np.isfinite(x).all()
            or not np.isfinite(pars).all()
            or abs(self.advance) > 13
            or abs(self.angle) > 20
            or not (
                0.8 <= self.spread <= 1.25
                and 0.8 <= self.length <= 1.25
                and 0 <= self.depth_scale <= 0.3
            )
        ):
            raise ValueError("Unsupported arch fit")
        q = x - self.origin
        # The posterior teeth are inferred. Ease expansion toward the molars.
        R = Rotation.from_rotvec([np.deg2rad(self.angle), 0.0, 0.0]).as_matrix()
        s = np.clip((q[:, 2] + 30) / 28, 0, 1)
        w = s * s * (3 - 2 * s)
        g = q @ R.T
        g[:, 0] *= 1 + (self.spread - 1) * (0.33 + 0.67 * w)
        g[:, 1] *= 1 + (self.length - 1) * w
        g[:, 2] += self.advance + np.clip(q[:, 2], -40, 2) * self.depth_scale
        g[:, 1] += self.vertical
        return g - q
