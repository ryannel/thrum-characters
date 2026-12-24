"""An isolated knee swing and an editable strain correction in bind space.

Coordinates are world-aligned Y-up in mm. At a single rotating joint all
descendants share the same pivot transform. Normalising a blend with the
identity quaternion is exact for that dual-quaternion case only.
"""

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from base import ramp
from .correctives import basis
from .elastic import stabilize


@dataclass
class Swing:
    posed: np.ndarray
    pivot: np.ndarray
    vector: np.ndarray
    blend: Rotation


def single_joint(v, pivot, vector, influence):
    a = np.asarray(v, dtype=float)
    p, d, w = (np.asarray(x, float) for x in (pivot, vector, influence))
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or not len(a)
        or p.shape != (3,)
        or d.shape != (3,)
        or w.shape != (len(a),)
        or not np.isfinite(a + p + d + w[:, None]).all()
        or np.linalg.norm(d) >= 180
        or w.min() < -1e-6
        or w.max() > 1.0 + 1e-6
    ):
        raise ValueError("Check isolated rotation, pivot and weights")
    w = w.clip(0.0, 1.0)[:, None]
    unit = np.array([0.0, 0.0, 0.0, 1.0])
    quat = Rotation.from_rotvec(np.deg2rad(d)).as_quat()
    r = Rotation.from_quat(w * quat + (1.0 - w) * unit)
    return Swing(r.apply(a - p) + p, p, d, r)


def knee(rest, joints, side, weights):
    if side not in ("Left", "Right"):
        raise ValueError("Check side")
    leg = side + "Leg"
    vec = dict(dict(basis())[leg])["Bend"]
    return single_joint(rest, joints[leg][0], vec, weights)


def support(rest, joints, side):
    if side not in ("Left", "Right"):
        raise ValueError("Check side")
    hip = joints[side + "UpLeg"][0]
    p = joints[side + "Leg"][0]
    radius = np.linalg.norm(hip - p)
    other = joints[("Right" if side == "Left" else "Left") + "Leg"][0]
    if radius < 1.0e-4 or abs(p[0] - other[0]) < 1.0e-4:
        raise ValueError("Degenerate leg frame")
    # Keep support on this side in the unposed, separated stance.
    x = (rest[:, 0] - 0.5 * (p[0] + other[0])) * np.sign(p[0] - other[0])
    return ramp(0.64 * radius, 0.26 * radius, np.linalg.norm(rest - p, axis=1)) * ramp(
        0, 0.07 * radius, x
    )


def slide(rest, quads, swing, free, *, floor=0.68):
    """Solve simultaneously on the control mesh and one refinement."""
    if not 0.25 <= floor <= 0.9 or not np.any(free > 0):
        raise ValueError("Check floor and support")
    z, stats = stabilize(
        0.001 * swing.posed,
        0.001 * rest,
        quads,
        free,
        floor=floor,
        pin=0.14,
        bend=0.24,
        levels=1,
        steps=80,
    )
    target = 1000.0 * z
    correction = swing.blend.inv().apply(target - swing.posed)
    correction[free <= 1.0e-5] = 0.0
    return correction, target, stats
