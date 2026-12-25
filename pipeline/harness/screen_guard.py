"""Camera constraints for a deforming lip near an already visible aperture."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.linalg import splu
from harness.visible_mouth import Border


def solve_fields(regularizer, pointwise, moments=()):
    """Least squares with many local observations and a few coupled measurements.

    Keep the local factor sparse. The Schur complement for whole-region
    measurements is small even when each one spans the entire lip.
    """
    if not pointwise or regularizer.shape[0] != regularizer.shape[1]:
        raise ValueError("Check local system")

    def merge(items):
        a = sparse.vstack([m for m, _ in items], format="csr")
        b = np.concatenate([b for _, b in items])
        if (
            b.shape != (a.shape[0],)
            or not np.isfinite(a.data).all()
            or not np.isfinite(b).all()
            or a.shape[1] != regularizer.shape[0]
        ):
            raise ValueError("Check observation rows")
        return a, b

    A, b = merge(pointwise)
    system = splu((regularizer + A.T @ A).tocsc())
    free = system.solve(A.T @ b)
    if not moments:
        return free
    L, d = merge(moments)
    B = system.solve(L.T.toarray())
    return free + B @ np.linalg.solve(np.eye(len(d)) + L @ B, d - L @ free)


@dataclass
class Aperture:
    contour: Border
    tree: cKDTree
    pitch: float

    @classmethod
    def from_mask(cls, mask, step):
        edge = Border.sample(mask, step)
        if not len(edge.xy) or not np.isfinite(step):
            raise ValueError("No visible opening")
        return cls(edge, cKDTree(edge.xy), step)

    def coordinates(self, pixels):
        """Signed normal offset from the old opening in camera-plane units.

        Positive lies outside. Only use locally, where normal correspondence
        is unambiguous. Recast the entire image to verify a fitted candidate.
        """
        p = np.asarray(pixels, float)
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError("Check screen coordinates")
        xy = p * self.pitch
        d, i = self.tree.query(xy)
        normal = self.contour.axis[i]
        offset = np.sum((xy - self.contour.xy[i]) * normal, axis=1)
        return offset, d, normal

    def crossing(self, before, current, margin=0.1, width=1.5):
        """Identify new occluders, even if the original edge did not move."""
        if not 0 <= margin < width or before.shape != current.shape:
            raise ValueError("Check near field")
        x, _, _ = self.coordinates(before)
        y, d, n = self.coordinates(current)
        # Preserve the earlier outline without asking the inner wall to
        # retreat. Bound the linear step when following a distant surface.
        target = np.minimum(x, margin)
        ok = (
            (x >= -self.pitch * 0.5)
            & ((y < target) | (d <= width))
            & (np.linalg.norm(n, axis=1) > 0.75)
        )
        return ok, n[ok], np.clip((target - y)[ok], -width, width)
