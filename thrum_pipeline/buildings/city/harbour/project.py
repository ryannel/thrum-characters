"""Unroll one wall band using an assumed length and two ground points.

Recover a smooth, approximate local scale field from repeated window sizes.
The fit is a prior for an editable street. It cannot determine metric scale.
"""

from dataclasses import dataclass, asdict
import math
import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Plate:
    start: tuple
    end: tuple
    span: float
    projection: str
    curve: float
    centre: float
    slope: tuple
    ppm: int = 48
    top: float = 23.0

    def __post_init__(self):
        if self.projection not in {"cylinder", "perspective", "flat"}:
            raise ValueError("Select cylinder, perspective or flat")
        if not (
            4 <= self.span <= 160
            and 10 <= self.top <= 40
            and 16 <= self.ppm <= 88
            and self.start[0] < self.end[0]
        ):
            raise ValueError("Check extent and sampling scale")
        if not np.isfinite(
            [*self.start, *self.end, *self.slope, self.curve, self.centre]
        ).all():
            raise ValueError("Invalid control values")
        if self.projection == "perspective" and abs(self.curve) >= 1.6:
            raise ValueError("Excessive perspective")
        if self.projection == "cylinder" and (
            abs(self.curve) * max(self.centre, 1 - self.centre) >= 1.36
            or self.curve < 0
        ):
            raise ValueError("Turn the camera towards the row first")

    @property
    def pixels(self):
        return self.end[0] - self.start[0]

    def spread(self, t):
        """Integral of local horizontal magnification along the baseline."""
        v = t - 0.5
        if self.projection == "flat" or abs(self.curve) < 1e-6:
            return t
        if self.projection == "cylinder":
            return np.tan((t - self.centre) * self.curve) / self.curve
        return v / (1 + v * self.curve)

    def gain(self, t):
        if self.projection == "flat" or abs(self.curve) < 1e-6:
            return np.ones_like(t)
        if self.projection == "cylinder":
            return 1 / np.cos((t - self.centre) * self.curve)
        return 1 / (1 + (t - 0.5) * self.curve)

    def parameter(self, x):
        d = self.spread(0) + x * (self.spread(1) - self.spread(0)) / self.span
        if self.projection == "flat" or abs(self.curve) < 1e-6:
            return d
        if self.projection == "cylinder":
            return np.arctan(d * self.curve) / self.curve + self.centre
        return 0.5 + d / (1 - d * self.curve)

    def project(self, x, z):
        """Local metres at the wall to original image coordinates."""
        t = self.parameter(x)
        dy = (
            z
            * self.pixels
            * (self.spread(1) - self.spread(0))
            / self.span
            / self.gain(t)
        )
        u = (
            self.start[0]
            + self.pixels * t
            - dy * (self.slope[0] + self.slope[1] * (t - 0.5))
        )
        v = self.start[1] + (self.end[1] - self.start[1]) * t - dy
        return u, v

    def unproject(self, u, v):
        t = (u - self.start[0]) / self.pixels
        for _ in range(7):
            dy = self.start[1] + (self.end[1] - self.start[1]) * t - v
            t = (
                u - self.start[0] + dy * (self.slope[0] + self.slope[1] * (t - 0.5))
            ) / self.pixels
        d = self.spread(1) - self.spread(0)
        return (
            self.spread(t) - self.spread(0)
        ) * self.span / d, dy * self.span * self.gain(t) / (self.pixels * d)

    def raster(self, image):
        x = np.arange(round(self.span * self.ppm), dtype=np.float32)[None, :] / self.ppm
        z = (
            self.top
            - np.arange(round(self.top * self.ppm), dtype=np.float32)[:, None]
            / self.ppm
        )
        u, v = self.project(x, z)
        return cv2.remap(
            image,
            np.float32(u),
            np.float32(v),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )

    def record(self):
        return asdict(self)


def columns(image, start, end):
    """Estimate vertical convergence from actual straight edges in the wall band."""
    left, base = start
    right, bottom = end
    scale = min(1.0, 2200 / (right - left))
    y = max(0, int(min(base, bottom) - 0.58 * (right - left)))
    tile = image[y : round(max(base, bottom)), int(left) : int(right)]
    small = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lines = cv2.createLineSegmentDetector().detect(
        cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    )[0]
    if lines is None:
        return (0.0, 0.0)
    a, b, c, d = lines.reshape(-1, 4).T
    v = abs(b - d)
    ok = (v > max(small.shape[0] * 0.032, 22)) & (abs(a - c) < v * 0.22)
    if ok.sum() < 10:
        return (0.0, 0.0)
    x = ((a + c)[ok] / (2 * small.shape[1]) - 0.5).astype(float)
    slope = ((a - c)[ok] / (b - d)[ok]).astype(float)
    confidence = np.minimum(v[ok] / 40, 3) ** 0.5

    def residual(p):
        return (slope - p[0] - p[1] * x) * confidence

    fit = least_squares(
        residual,
        [0.0, 0.0],
        loss="soft_l1",
        f_scale=0.012,
        bounds=([-0.2, -0.4], [0.2, 0.4]),
    )
    return tuple(map(float, fit.x))


def optics(boxes, mode, start, end):
    """Fit appearance width ~ k² and height ~ k, using tall examples per strip."""
    span = end[0] - start[0]
    x, y, u, v, p = boxes.T
    t = ((x + u) * 0.5 - start[0]) / span
    z = (start[1] + (end[1] - start[1]) * t - (y + v) * 0.5) / span
    good = (
        (p > 0.32)
        & (v - y > (u - x) * 0.88)
        & (z > 0.038)
        & (z < 0.42)
        & (t >= 0)
        & (t <= 1)
    )
    records = []
    for mid in np.arange(0.05, 1, 0.1):
        keep = (abs(t - mid) < 0.07) & good
        if np.count_nonzero(keep) < 3:
            continue
        w, h = np.percentile(
            np.stack([(u - x)[keep], (v - y)[keep]]) / span, 76, axis=1
        )
        records.append([float(np.median(t[keep])), float(w), float(h)])
    if len(records) < 4 or mode == "flat":
        return 0.0, 0.5, records
    x, w, h = np.array(records).T

    def residual(p):
        width, height, angle, centre = p
        if mode == "perspective":
            scale = 1 + (x - 0.5) * angle
        else:
            scale = np.cos((x - centre) * angle).clip(0.09, 1.0)
        return np.r_[
            np.log(w / (width * scale**2)) * 0.67, np.log(h / (height * scale))
        ]

    init = [np.median(w), np.median(h), 0.6, 0.5]
    bounds = (
        [0.001, 0.001, 0.0 if mode == "cylinder" else -1.32, -0.06],
        [0.35, 0.35, 2.1 if mode == "cylinder" else 1.32, 1.06],
    )
    solve = least_squares(
        residual, init, loss="soft_l1", f_scale=0.073, bounds=bounds, max_nfev=300
    )
    _, _, angle, centre = solve.x
    if mode == "cylinder":
        angle = min(angle, 1.26 / max(centre, 1 - centre))
    else:
        centre = 0.5
    return float(angle), float(centre), records


def anchors(image, control):
    h, w = image.shape[:2]
    base = np.array(control["baseline"], float) * w / control.get("markup_width", w)
    if (
        base.shape != (2, 2)
        or not np.isfinite(base).all()
        or not (np.all(base >= 0) and np.all(base <= [w, h]))
    ):
        raise ValueError("Use left and right ground coordinates within the image")
    if (
        base[1, 0] - base[0, 0] < 128
        or abs(base[1, 1] - base[0, 1]) > (base[1, 0] - base[0, 0]) * 0.42
    ):
        raise ValueError("Select a wider, near-horizontal run")
    return [tuple(map(float, p)) for p in base]


def fit(image, control, boxes):
    start, end = anchors(image, control)
    mode = control["projection"]
    curve, centre, records = optics(boxes, mode, start, end)
    if not math.isfinite(curve):
        raise ValueError("Failed to estimate projection")
    slope = columns(image, start, end)
    return Plate(
        start, end, float(control["frontage"]), mode, curve, centre, slope
    ), records
