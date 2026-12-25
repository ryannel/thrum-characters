"""An articulated, volume-matched tongue blade in the oral frame (mm, +Y up, +Z anterior)."""

import numpy as np
from base import ramp
from harness.lingual_volume import volume, conserve, closed


class TonguePose:
    """Independent transverse and longitudinal control at fixed material sites.

    'release' is the measured response to switching off a template feature
    through its intervening transforms. Keep the root fixed for every mode.
    The resting volume refers to the current jaw assembly.
    """

    names = (
        "release",
        "body_lift",
        "roll",
        "slide",
        "reach",
        "flank",
        "rise",
        "apex",
        "tilt",
        "taper",
    )
    limits = np.array(
        [
            [0, 1],
            [-1.8, 2.8],
            [-2.8, 2.8],
            [-3.0, 3.0],
            [-4.0, 3.0],
            [-2.4, 2.4],
            [-2.0, 2.0],
            [-2.0, 2.0],
            [-3.0, 3.0],
            [-2.5, 2.5],
        ]
    )

    def __init__(self, material, rest, posed, tri, release):
        if (
            np.ndim(material) != 2
            or material.shape[1] != 3
            or len(material) < 12
            or any(
                q.shape != material.shape or not np.isfinite(q).all()
                for q in (material, rest, posed, release)
            )
        ):
            raise ValueError("Check tongue sites")
        closed(tri, len(material))
        self.base = posed.copy()
        self.tri = tri
        self.volume = volume(rest, tri)
        s = np.ptp(material[:, 2]) / 62.0
        if (
            not 0.63 < s < 1.6
            or self.volume <= 0
            or abs(volume(posed, tri) / self.volume - 1) > 0.09
            or np.linalg.norm(release, axis=1).max() > s * 9.0
        ):
            raise ValueError("Check tongue scale, orientation and volume")
        t = (material[:, 2].max() - material[:, 2]) / np.ptp(material[:, 2])
        spread = np.percentile(material[:, 0], [5, 95])
        if np.ptp(spread) < s * 12:
            raise ValueError("Check transverse scale")
        x = (material[:, 0] - np.mean(spread)) / (0.5 * np.ptp(spread))
        mobile = ramp(0.72, 0.25, t)
        apex = ramp(0.25, 0.025, t)
        ridge = mobile * ramp(0.01, 0.20, t)
        # Distribute changes in volume through the interior body while
        # minimizing changes to the photographed blade and its fixed root.
        self.band = ramp(0.28, 0.53, t) * ramp(0.96, 0.72, t)
        y = material[:, 1]
        height = np.percentile(y[t < 0.5], [10, 90])
        if np.ptp(height) < s * 2 or np.max(self.band) < 0.65:
            raise ValueError("Invalid tongue extent")
        dorsal = ramp(*height, y)
        d = self.modes = np.zeros((len(self.names), len(x), 3))
        d[0] = release * ramp(0.79, 0.52, t)[:, None]
        d[1, :, 1] = s * mobile
        d[2, :, 1] = s * x * mobile
        d[3, :, 0] = s * mobile
        d[4, :, 2] = s * mobile
        d[5, :, 0] = s * x * mobile
        d[6, :, 1] = s * ridge * dorsal
        d[7, :, 1] = s * apex
        d[8, :, 2] = s * x * mobile
        d[9, :, 0] = s * x * apex
        if not np.isfinite(d).all():
            raise ValueError("Invalid modes")

    def fit(self, weights):
        q = np.asarray(weights, dtype=float)
        if (
            q.shape != (len(self.names),)
            or not np.isfinite(q).all()
            or np.any(q < self.limits[:, 0])
            or np.any(q > self.limits[:, 1])
        ):
            raise ValueError("Outside calibrated travel")
        draft = self.base + np.einsum("i,ijk->jk", q, self.modes)
        return conserve(draft, self.tri, self.volume, self.band)

    def between(self, half, delta):
        """One unit midpoint key with driver 4t(1-t), zero at both ends."""
        if (
            half.shape != self.base.shape
            or delta.shape != half.shape
            or not np.isfinite(half + delta).all()
        ):
            raise ValueError("Check intermediate shape")
        x = half + 0.5 * delta
        return conserve(x, self.tri, self.volume, self.band) - x
