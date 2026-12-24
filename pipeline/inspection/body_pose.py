"""Audit body pose before using the images as evidence for surface movement.

Only one uniform image scale and translation, with bearing supplied by the
shot. Retain the joint residuals, including low-confidence observations. The
body guide is the motion request. Only measurements from the photograph count
as evidence of what was actually performed.
"""

from dataclasses import dataclass
import numpy as np
from inspection.kinetics import length

# Sapiens2 in native order. Shoulders, elbows, hips, knees, ankles, wrists.
POINTS = tuple(
    s + k
    for k in ("Arm", "ForeArm", "UpLeg", "Leg", "Foot", "Hand")
    for s in ("Left", "Right")
)
INDICES = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 62, 41)
SEGMENTS = (("Arm", "ForeArm"), ("ForeArm", "Hand"), ("UpLeg", "Leg"), ("Leg", "Foot"))
WIRES = tuple(
    [(i, i + 1) for i in (0, 4)]
    + [
        (s + i, s + j)
        for s in [0, 1]
        for i, j in [(0, 2), (2, 10), (0, 4), (4, 6), (6, 8)]
    ]
)
PRIORS = np.array([1.0, 1.0, 0.32, 0.32, 0.9, 0.9, 0.46, 0.46, 1.0, 1.0, 0.24, 0.24])


def body_points(joints):
    return np.stack([joints[k][0] for k in POINTS]).astype(float)


def observed(pose, size):
    if pose.shape != (63, 3) or not np.isfinite(pose).all():
        raise ValueError("Check body landmarks")
    p = pose[list(INDICES)]
    return p[:, :2] * size - 0.5, p[:, 2]


def project(points, R):
    return (points @ R.T)[:, :2] * [1.0, -1.0]


@dataclass
class Placement:
    R: np.ndarray
    scale: float
    center: np.ndarray
    confidence: np.ndarray
    residual: np.ndarray

    def pixels(self, p):
        return project(p, self.R) * self.scale + self.center

    def residuals(self):
        return length(self.residual)

    def usable(self):
        return self.confidence >= 0.30


def calibrate(points, pixels, confidence, R, height):
    if (
        points.shape != (12, 3)
        or pixels.shape != (12, 2)
        or confidence.shape != (12,)
        or not all(np.isfinite(a).all() for a in (points, pixels, confidence, R))
        or R.shape != (3, 3)
        or not np.allclose(R.T @ R, np.eye(3), atol=1.0e-6)
        or np.linalg.det(R) < 0.999
        or not 640 < height < 2700
    ):
        raise ValueError("Check skeleton and bearing")
    a = project(points, R)
    base = PRIORS * np.clip((confidence - 0.15) / 0.55, 0.0, 1.0)
    if np.count_nonzero(base) < 5 or np.ptp(a[base > 0, 1]) < 0.42 * height:
        raise ValueError("Insufficient body anchors")
    w = base
    for _ in range(12):
        w = w / w.sum()
        x = a - w @ a
        y = pixels - w @ pixels
        scale = float((w @ (x * y).sum(1)) / (w @ (x * x).sum(1)))
        if not 0.007 < scale < 18:
            raise ValueError("Check image scale")
        offset = w @ pixels - scale * (w @ a)
        residual = (pixels - (a * scale + offset)) / scale
        w = base / np.sqrt(1 + (length(residual) / (0.027 * height)) ** 2)
    return Placement(R, scale, offset, confidence, residual)


def projected_angle(a, b, c, minimum):
    d, e = b - a, c - b
    if min(length(d), length(e)) < minimum:
        return None
    return float(
        np.degrees(np.arccos(np.clip(d @ e / (length(d) * length(e)), -1.0, 1.0)))
    )


def articulation(points, uv, fit, height):
    screen = fit.pixels(points) / fit.scale
    result = {}
    for s, side in enumerate(("left", "right")):
        for name, triple in [
            ("elbow", [0, 2, 10]),
            ("knee", [4, 6, 8]),
            ("arm", [4, 0, 2]),
            ("hip", [0, 4, 6]),
        ]:
            ids = np.array(triple) + s
            estimate = projected_angle(*(uv[ids] / fit.scale), 0.064 * height)
            mesh = projected_angle(*screen[ids], 0.064 * height)
            delta = (
                None
                if (estimate is None or mesh is None or not fit.usable()[ids].all())
                else estimate - mesh
            )
            result[side + "_" + name] = dict(observed=estimate, mesh=mesh, delta=delta)
    return result


NAMES = tuple(
    s + "_" + k
    for k in ("shoulder", "elbow", "hip", "knee", "ankle", "wrist")
    for s in ("left", "right")
)
LINKS = {
    "upper_arm": (0, 2),
    "forearm": (2, 10),
    "flank": (0, 4),
    "thigh": (4, 6),
    "shin": (6, 8),
}


def projected_links(points, uv, fit, height):
    """Gate individual segments before looking for differences in anatomy."""
    out = {}
    p = fit.pixels(points) / fit.scale
    for side, name in enumerate(("left", "right")):
        for label, (i, j) in LINKS.items():
            a, b = i + side, j + side
            want = (uv[b] - uv[a]) / fit.scale
            got = p[b] - p[a]
            shortest = min(length(want), length(got))
            xy = float(max(fit.residuals()[[a, b]]))
            span = float(length(want) - length(got))
            gap = float(length(want - got))
            angle = projected_angle(-want, np.zeros(2), got, 0.072 * height)
            if not fit.usable()[[a, b]].all():
                status = "insufficient"
            elif angle is None:
                status = "foreshortened"
            elif (
                angle > 16.0
                or xy > height * 0.054
                or abs(span) > max(shortest * 0.22, 0.032 * height)
            ):
                status = "rejected"
            elif (
                angle > 8.0
                or xy > height * 0.029
                or abs(span) > max(shortest * 0.11, 0.018 * height)
            ):
                status = "caution"
            else:
                status = "usable"
            out[name + "_" + label] = dict(
                start=a,
                end=b,
                status=status,
                angle=angle,
                worst_mm=xy,
                gap_mm=gap,
                span_mm=span,
                observed=float(length(want)),
                mesh=float(length(got)),
            )
    return out


def rank(fit, height):
    """Sort alternate attempts without seeing a surface. Never use as a pass."""
    d = fit.residuals() / height
    bounded = np.minimum(d, 0.058)
    return float(np.mean(np.where(fit.usable(), bounded, 0.058)))
