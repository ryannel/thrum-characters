"""Changes to oriented surface area on matched triangles in the same pose.

The comparison assumes that both meshes already share one physical frame.
Negative projection can be due to a fold, rotation or wrong correspondence.
Use the triangle witnesses and a matched-layer ablation to distinguish them.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Orientation:
    normal_cosine: np.ndarray
    area_ratio: np.ndarray

    def summary(self):
        return dict(
            count=len(self.normal_cosine),
            negative=int(np.count_nonzero(self.normal_cosine < 0.0)),
            least_cosine=float(self.normal_cosine.min()),
            least_area=float(self.area_ratio.min()),
            largest_area=float(self.area_ratio.max()),
            weakest_triangle=int(self.normal_cosine.argmin()),
        )


def compare(reference, observed, tri):
    a, b, t = np.asarray(reference, float), np.asarray(observed, float), np.asarray(tri)
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or a.shape != b.shape
        or not np.isfinite(a + b).all()
        or t.ndim != 2
        or t.shape[1] != 3
        or not len(t)
        or t.dtype.kind not in "ui"
        or t.min() < 0
        or t.max() >= len(a)
    ):
        raise ValueError("Check matched oriented triangles")

    def normal(v):
        x, y, z = v[t].transpose(1, 0, 2)
        return np.cross(y - x, z - x)

    first, second = normal(a), normal(b)
    area = np.linalg.norm(first, axis=1)
    final = np.linalg.norm(second, axis=1)
    if area.min() < 1.0e-10:
        raise ValueError("Degenerate reference face")
    cosine = np.einsum("ij,ij->i", first, second) / (area * np.maximum(1.0e-14, final))
    return Orientation(np.clip(cosine, -1.0, 1.0), final / area)
