"""An eye-local gaze displacement shared by the rim and the inner lining.

Coefficients are dimensionless design parameters. This creates editable
endpoint displacements. Linear combinations still require swept checks.
"""

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Follow:
    lift: float = 0.36
    drop: float = 0.46
    lower: float = 0.115
    lateral: float = 0.075

    def __post_init__(self):
        if not (
            0 <= self.lift <= 0.8
            and 0 <= self.drop <= 0.8
            and 0 <= self.lower <= 0.6
            and 0 <= self.lateral <= 0.5
        ):
            raise ValueError("Check fraction of globe rotation")

    def arc(self, v, center, radius, outer, inner, *, yaw=0.0, pitch=0.0):
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or center.shape != (3,)
            or radius.shape != (3,)
            or not np.isfinite(v).all()
            or not np.isfinite(center + radius).all()
            or not np.all(radius > 0.0)
            or not abs(yaw) <= 25.0
            or not abs(pitch) <= 20.0
        ):
            raise ValueError("Check eye coordinates")
        for a in (outer, inner):
            if (
                a.ndim != 2
                or a.shape[1] != 28
                or a.shape[0] < 8
                or a.dtype.kind not in "ui"
                or a.max() >= len(v)
                or a.min() < 0
                or np.unique(a).size != a.size
            ):
                raise ValueError("Check ring indices")
        if (
            not np.array_equal(outer[0], inner[0])
            or len(np.intersect1d(outer, inner)) != 28
        ):
            raise ValueError("Shared rim required")
        # Corners are anchored. Spread loading smoothly along the arc.
        # Both surfaces of the free edge receive the same angular motion.
        col = np.arange(28)
        upper = col < 13
        s = np.where(upper, col / 13.0, (col - 13.0) / 15.0)
        lever = np.sin(s * np.pi) ** 1.4
        vertical = np.where(upper, self.lift if pitch >= 0.0 else self.drop, self.lower)
        angles = lever[:, None] * np.column_stack(
            [-pitch * vertical, np.full(28, yaw * self.lateral), np.zeros(28)]
        )
        result = np.zeros_like(v, dtype=float)
        for group, first, last in ((outer, 3.0, 11.0), (inner, 2.0, 9.0)):
            u = np.clip((np.arange(len(group)) - first) / (last - first), 0.0, 1.0)
            beta = 1.0 - u**2 * (3.0 - 2.0 * u)
            rot = Rotation.from_rotvec(
                np.deg2rad((beta[:, None, None] * angles).reshape(-1, 3))
            )
            p = (v[group.ravel()] - center) / radius
            result[group.ravel()] = (rot.apply(p) - p) * radius
        return result

    def apply(self, fields, v, c, r, outer, inner, side):
        if side not in ["Right", "Left"]:
            raise ValueError("Check side")
        outward = -1.0 if side == "Right" else 1.0
        for key, x, y in [
            ("Up", 0.0, 18.0),
            ("Down", 0.0, -18.0),
            ("In", -22.0 * outward, 0.0),
            ("Out", 22.0 * outward, 0.0),
        ]:
            tag = "eyeLook" + key + side
            if tag not in fields:
                raise ValueError("Missing gaze axis")
            # Keep remote displacements beyond the two orbital strips.
            field = self.arc(v, c, r, outer, inner, yaw=x, pitch=y)
            for loop in (outer, inner):
                fields[tag][loop] = field[loop]
