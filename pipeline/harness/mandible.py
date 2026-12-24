"""Fit a translating hinge from the paired ears and the seated lower incisors.

All positions in the skull frame are millimetres. This is a geometric prior
for the unseen condyles, not a reconstruction of a particular joint surface.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from harness.occlusal_slide import jaw
from harness.lingual_volume import volume, conserve, closed
from base import ramp


@dataclass(frozen=True)
class Path:
    pivot: np.ndarray
    axis: np.ndarray
    angle: float
    travel: np.ndarray

    def move(self, p, t):
        return jaw(p, t, self.axis, self.angle, self.pivot, self.travel)


def path(ears, seam, incisor, basis, drop, retreat=0.215):
    """Match the maximum vertical excursion and estimate sagittal travel.

    Radius and inclination are inferred in a head-local, gravity-up frame.
    Solve rotation and translation together. More rearward virtual condyles
    require less rotation for the same measured incisal drop.
    """
    if (
        np.shape(ears) != (2, 3)
        or np.shape(basis) != (3, 3)
        or not np.all(np.isfinite(ears))
    ):
        raise ValueError("Check left and right ear anchors and orientation")
    arm = np.mean(ears, axis=0) - seam
    x = basis[0].copy()
    y = np.array([0.0, 1.0, 0.0])
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    if not np.allclose(basis @ basis.T, np.eye(3), atol=1.0e-5) or z @ basis[2] < 0.85:
        raise ValueError("Check upright head-local coordinates")
    center = seam + 0.82 * (arm @ y) * y + 0.70 * (arm @ z) * z
    start = incisor - center
    length = start @ z
    if not (
        63.0 < length < 135.0
        and 0.09 < drop / length < 0.45
        and 0.04 <= retreat <= 0.43
        and 9.0 < -start @ y < 64.0
    ):
        raise ValueError("Check scale and opening")

    def turn(a):
        return jaw(incisor, 1.0, x, a, center, np.zeros(3)) - incisor

    # The articular path runs anterior and inferior. Infer its length with
    # a shared slope instead of permitting an unconstrained tooth offset.
    def glide(a):
        return (z - 0.62 * y) * (-drop * retreat - turn(a) @ z)

    angle = brentq(lambda a: (turn(a) + glide(a)) @ y + drop, 0.01, 0.59)
    if not 0.0 < glide(angle) @ z < 0.19 * length:
        raise ValueError("Unphysical translation")
    return Path(center, x, angle, glide(angle))


def follow(p, faces, seam, swing, raise_tip=0.0, reach=0.0, follow=0.94):
    """Transport the blade with the mandible while holding the root."""
    closed(faces, len(p))
    x, y, z = (p - seam).T
    k = np.ptp(z) / 62.0
    if not (0.67 < k < 1.46) or not 0.0 <= follow <= 1.0:
        raise ValueError("Check tongue and scale")
    z = z / k
    active = ramp(-82.0, -42.0, z)
    blade = ramp(-55.0, -24.0, z)
    band = ramp(-85.0, -62.0, z) * ramp(-24.0, -43.0, z)
    goal = volume(p, faces)

    def target(t):
        pos = p + (swing.move(p, t) - p) * np.c_[active, follow * active, active]
        pos += np.outer(blade, [0.0, raise_tip, reach]) * k * t
        return conserve(pos, faces, goal, band)

    full = target(1.0)
    return full - p, target(0.5) - 0.5 * (full + p)


def lining(p, seam, old, target, span, top=-3.0, bottom=-17.0):
    """Transport a material patch on the old mandibular path to the new one.

    Lower lip, oral wall and chin share the change in frame at full opening.
    The upper sulcus and cranial attachments stay on their original path.
    Falloff distances scale with interocular span. No face-specific masks.
    """
    from scipy.spatial.transform import Rotation

    if not 42.0 < span < 88.0 or not -31.0 <= bottom < top <= 6.0:
        raise ValueError("Check head scale and the lower wall")
    if len(p) == 0 or not np.isfinite(p).all():
        raise ValueError("Check samples")
    rot = Rotation.from_rotvec(old.axis * old.angle).as_matrix()
    local = (p - old.pivot - old.travel) @ rot + old.pivot
    x, y, z = ((p - seam) * (63.0 / span)).T
    w = (
        ramp(-113.0, -58.0, z)
        * ramp(69.0, 34.0, abs(x))
        * ramp(-98.0, -56.0, y)
        * ramp(top, bottom, y)
    )
    return w[:, None] * (target.move(local, 1.0) - p)
