"""Propagate measured and inferred cross-sections as editable material relief.

CPU reference path. Inputs are projected rays and registered measurements.
No feedback from any comparison camera, texture colour or light at playback.
"""

import numpy as np
import cv2
from base import ramp
from inspection.creases import peaks, sample
from harness.furrows import blur
from harness.crease_fit import solve, directions_to_texture
from raster import raster, interp


def equations(probe, cam, posed, uv, gain, size, *, anchors=False):
    """Residual only for reproducible inward changes spanning at least two banks."""
    ids, tri, fr, pts = probe.ids, probe.tri, probe.frame, probe.points
    turn = probe.report["turn"]
    flags = turn["labels"]
    use = (
        np.isin(flags, ["close", "deficit", "opposed", "excess"])
        & (turn["signal"] > 0.0)
        & (pts[:, 5] >= 0.20)
    )
    # Estimate holds from the source pair alone. Include quiet and reverse
    # responses, whether or not the current mesh already matches them.
    if anchors:
        (a, ga), (b, gb), (_, mesh) = turn["raw"]
        quiet = ga & gb & mesh & (np.maximum(abs(a), abs(b)) < 1.65)
        use |= quiet | np.isin(flags, ["close", "deficit", "opposed", "excess"])
    if not np.any(use):
        return None
    d = np.deg2rad(np.clip(turn["signal"][use] - turn["value"][use], -18.0, 24.0))
    J = directions_to_texture(
        posed[ids], tri, fr, cam.R, pts[use], probe.step, uv[ids], gain[ids], size
    )
    if anchors:
        scale = np.where(quiet[use], 1.6, 1.0)
        J = J.multiply(scale[:, None]).tocsr()
        d *= scale
    return J, d


def lookup(probe, camera, posed, uv, weight, size):
    """Return pose projection per texel and offset within the shared chart."""
    ids, tri = probe.ids, probe.tri
    ij = tri[(weight[ids][tri] > 0.02).all(1)]
    if not len(ij):
        raise ValueError("No visible skin")
    points = uv[ids].astype("f").copy()
    points[:, :2] = points[:, :2] * [size[0], -size[1]] + [-0.5, size[1] - 0.5]
    off = np.floor(points[ij, :2].min((0, 1)) - 1).astype(int)
    wh = np.ceil(points[ij, :2].max((0, 1)) - off + 2).astype(int)
    if (off < 0).any() or (off + wh > size).any():
        raise ValueError("Chart has insufficient padding")
    points[:, :2] -= off
    hit, br, _ = raster(points, ij, *wh)
    xy = probe.plane.clip(camera.project(posed[ids]))
    screen = interp(xy, ij, hit, br)
    screen[hit < 0] = -1.0e4
    return off, screen


def groove(probe, side, *, amount=1.55, width=1.12, supported=False):
    """A bounded prior from line length, contrast and likely width.

    Only line position, orientation and width are from the photo. Recess
    and shoulder heights are priors and get checked separately on reload.
    """
    if side not in ("L", "R") or not 0.1 <= width <= 3.0 or not 0 <= amount <= 3.0:
        raise ValueError("Check crease shape")
    data = probe.report["turn"]
    f = np.array(probe.points, float)
    step = float(probe.step)
    h, w = probe.photo.shape[:2]
    amp = np.nan_to_num(data["signal"])
    old = np.nan_to_num(data["value"])
    ra = f[:, 5]
    # Local direction is robust even if the image's dark fold has very little depth.
    support = ramp(-1.0, 7.0, amp) * 0.48 + 0.52
    support *= ramp(0.09, 0.65, f[:, 4]) ** 0.34
    support *= ramp(22.0, 9.0, old) * 0.67 + 0.33
    support *= ramp(0.13, 0.25, ra)
    back = peaks(probe.source, step, np.ones((h, w), bool))
    occ = np.zeros((h, w), "f")
    for x, y, nx, ny, a, r in back:
        cv2.circle(occ, (int(x), int(y)), max(1, int(round(r / step))), float(a), -1)
    support *= 1.0 - 0.55 * sample(blur(occ, 0.5 / step), f[:, :2])
    if supported:
        eligible = np.isin(
            data["labels"], ["deficit", "close", "opposed", "excess"]
        ) & (amp > 0)
        support *= eligible
    coverage = np.zeros((h, w))
    groove = np.zeros_like(coverage)
    radius = int(np.ceil(4.0 / step))
    y, x = (np.mgrid[-radius : radius + 1, -radius : radius + 1]) * step
    for i, (cx, cy, nx, ny, a, r) in enumerate(f):
        if support[i] < 0.10:
            continue
        X, Y = int(cx), int(cy)
        # Fill a smooth anisotropic band along the line.
        sigma = width * (0.23 + 0.46 * r)
        along = 0.81 + 0.26 * r
        b = ((x * nx + y * ny) / sigma) ** 2
        t = ((y * nx - x * ny) / along) ** 2
        w0 = np.exp(-0.5 * t - 0.26 * b)
        d = (0.48 * r + 0.22) * support[i]
        win = np.s_[
            max(0, Y - radius) : min(Y + radius + 1, h),
            max(0, X - radius) : min(X + radius + 1, w),
        ]
        src = np.s_[
            max(0, radius - Y) : min(2 * radius + 1, h + radius - Y),
            max(0, radius - X) : min(2 * radius + 1, w + radius - X),
        ]
        fall = np.exp(-0.5 * b) - 0.42 * np.exp(-0.09 * b)
        coverage[win] += w0[src]
        groove[win] -= (d * w0 * fall)[src]
    shaped = groove / (coverage + 1.6)
    shaped = blur(shaped, 0.14 / step)
    shaped -= blur(shaped, 1.3 / step)
    u = 33 if side == "R" else 263
    p = probe.active[u]
    y, x = np.indices((h, w))
    a = (x - p[0]) * step * (-1 if side == "R" else 1)
    b = (y - p[1]) * step
    gate = ramp(-0.2, 2.1, a) * ramp(17.0, 12.0, np.hypot(a, b))
    return shaped * gate * amount


def project(screen, frame, h):
    """Reject unavailable, occluded or foreshortened rays during transfer."""
    x, y, z = screen.transpose(2, 0, 1).astype("f")

    def pull(item):
        return cv2.remap(item.astype("f"), x, y, cv2.INTER_LINEAR)

    diff = abs(z - pull(frame.depth))
    support = (
        ramp(1.65, 0.43, diff)
        * ramp(0.34, 0.72, pull(frame.normal[:, :, 2]))
        * pull(frame.part == 1)
    )
    return pull(h) * support, support


def blend(views, size, attenuate=True):
    """Cameras with direct support for the same eye vote once per texel."""
    w, h = size
    total = np.zeros((h, w), "f")
    weight = np.zeros_like(total)
    by_zone = {}
    for area, camera, offset, signal, confidence in views:
        if camera in by_zone.setdefault(area, set()):
            raise ValueError("Duplicate view")
        by_zone[area].add(camera)
    for area, camera, offset, signal, confidence in views:
        x, y = offset
        rows, cols = signal.shape
        if (
            x < 0
            or y < 0
            or x + cols > w
            or y + rows > h
            or signal.shape != confidence.shape
        ):
            raise ValueError("Invalid material window")
        cut = np.s_[y : y + rows, x : x + cols]
        scale = 0.60 if attenuate and len(by_zone[area]) == 1 else 1.0
        total[cut] += signal * scale
        weight[cut] += confidence
    return 0.45 * np.tanh((total / np.maximum(weight, 1.0)) / 0.45)


def combine(rows, samples, size, stage):
    if stage not in ("prior", "angles", "combined", "evidence", "holds", "restrained"):
        raise ValueError("Check stage")
    if not rows:
        raise ValueError("No measured support for creases")
    if stage == "angles":
        return solve(rows, size, smooth=0.58, weight=0.14, steps=250)
    prior = blend(samples, size, attenuate=stage != "prior")
    if stage == "prior":
        return prior, dict(peak=float(abs(prior).max()))
    return solve(
        [(J, b * 0.95) for J, b in rows],
        size,
        smooth=2.4,
        weight=0.29,
        steps=425,
        prior=prior * (0.50 if stage == "restrained" else 0.97),
        limit=0.30,
    )
