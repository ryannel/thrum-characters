"""First variations of visible area, centre and span on a projected mesh.

Rows multiply *outward* speed on each horizontal or vertical pixel face.
Use these for candidate generation. Measure the actual new visible set for
acceptance, especially when an object appears or a contour merges.
"""

from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class Boundary:
    inside: np.ndarray
    outside: np.ndarray
    outward: np.ndarray
    at: np.ndarray
    step: float

    @classmethod
    def grid(cls, mask, step, *, allow_crop=False):
        # If requested, integrate *only* what is inside a fixed rectangular
        # camera window. The window itself has zero normal velocity.
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != bool
            or mask.ndim != 2
            or not mask.any()
            or not 0 < step < 10
            or mask.all()
            or (not allow_crop and (mask[[0, -1]].any() or mask[:, [0, -1]].any()))
        ):
            raise ValueError(
                "An interior visible region and a valid pixel pitch are required"
            )
        # A digital interface is made up of complete, axis-aligned faces.
        # Using a smoothed normal with this measure would overweight diagonals.
        direction = []
        ids = []
        for axis in (0, 1):
            q = np.diff(mask.astype("b"), axis=axis)
            y, x = np.nonzero(q)
            n = -q[y, x].astype(float)
            a = y * mask.shape[1] + x
            b = a + (mask.shape[1] if axis == 0 else 1)
            ids.append(np.c_[np.where(n > 0, a, b), np.where(n > 0, b, a)])
            direction.append(n[:, None] * np.eye(2)[1 - axis])
        i, j = np.vstack(ids).T
        normal = np.vstack(direction)
        xy = np.stack(np.unravel_index(i, mask.shape)[::-1], axis=1)
        return cls(i, j, normal, (xy + 0.5 * normal) * step, step)

    def variation(self, mask, *, sigma=0.45, tail=0.02):
        """The implicit derivative of the softened quantile gives span.

        The exact observable uses hard percentiles. Smoothing here only
        regularises the derivative where discrete columns change rank.
        A zero-speed edge contributes no flux even at an occlusion.
        """
        if not (
            0 < sigma < 10
            and 0 < tail < 0.5
            and mask.ndim == 2
            and mask.dtype == bool
            and mask.ravel()[self.inside].all()
            and not mask.ravel()[self.outside].any()
        ):
            raise ValueError("Check area support")
        y, x = np.nonzero(mask)
        xy = np.column_stack([x, y]) * self.step
        area = len(x) * self.step**2
        center = xy.mean(0)
        values = [area, *center]
        rows = [np.ones(len(self.inside)), *((self.at - center).T / area)]
        for axis in (0, 1):
            data = xy[:, axis]
            pos = self.at[:, axis]
            a, b = np.quantile(data, [tail, 1.0 - tail])
            span = np.zeros_like(pos)
            for q, v, sign in ((tail, a, -1.0), (1.0 - tail, b, 1.0)):
                d = (data - v) / sigma
                density = (
                    np.exp(-0.5 * d * d).sum()
                    * self.step**2
                    / (np.sqrt(2 * np.pi) * sigma)
                )
                span += sign * (q - ndtr((v - pos) / sigma)) / density
            values.append(b - a + self.step)
            rows.append(span)
        return np.asarray(values), np.stack(rows) * self.step
