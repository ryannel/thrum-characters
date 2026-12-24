"""A common metric crop for observation pixels and evaluated triangles."""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class Plane:
    center: np.ndarray
    pitch: float
    size: tuple
    step: float

    def __post_init__(self):
        if (
            not np.isfinite(self.center).all()
            or np.shape(self.center) != (2,)
            or not 0.01 <= self.pitch <= 5.0
            or not 0.03 <= self.step <= 2.0
            or len(self.size) != 2
            or not all(isinstance(n, int) and 16 <= n <= 4096 for n in self.size)
        ):
            raise ValueError("Check crop and scale")

    def uv(self, xy):
        return (xy - self.center) * (self.pitch / self.step) + (
            np.array(self.size) - 1.0
        ) * 0.5

    def pixels(self):
        return np.indices(self.size[::-1], dtype=np.float32)[::-1].transpose(1, 2, 0)

    def photo(self, image, warp):
        if (
            np.shape(warp) != (2, 3)
            or not np.isfinite(warp).all()
            or abs(np.linalg.det(warp[:, :2])) < 0.01
        ):
            raise ValueError("Check registration")
        m = warp.astype(float) * (self.pitch / self.step)
        m[:, 2] = self.uv(warp[:, 2])
        corners = np.array(
            [
                [0, 0],
                [0, self.size[1] - 1],
                [self.size[0] - 1, 0],
                np.subtract(self.size, 1),
            ]
        )
        back = cv2.invertAffineTransform(m)
        samples = corners @ back[:, :2].T + back[:, 2]
        if (samples < 0).any() or (samples > np.subtract(image.shape[1::-1], 1)).any():
            raise ValueError("Truncated observation")
        return cv2.warpAffine(image, m, self.size, flags=cv2.INTER_LINEAR)

    def clip(self, xyz):
        screen = xyz.copy()
        screen[:, :2] = self.uv(screen[:, :2])
        return screen
