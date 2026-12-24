"""Camera tests from the reference silhouettes alone.

Two cameras observing a complete object have a common supporting plane
through their optical centres. Compare tangent planes directly and keep
the points attaining the maxima. They need not be the same surface point.
A second, denser test asks if a ray has any support in every other mask.
Neither check uses a head mesh, an ear position or a tooth label.
"""

from itertools import combinations
import cv2
import numpy as np


def unit(x):
    size = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(size < 1.0e-8) or not np.isfinite(x).all():
        raise ValueError("Degenerate baseline")
    return x / size


def contour(mask, size, cut):
    """External contour, in original pixel centres. Exclude the open base."""
    if (
        mask.ndim != 2
        or mask.dtype != bool
        or min(mask.shape) < 40
        or np.shape(size) != (2,)
        or not np.isfinite([*size, cut]).all()
        or not 0 < cut < size[1]
        or min(size) < 40
    ):
        raise ValueError("Check outline input")
    curves = cv2.findContours(
        mask.astype("B"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]
    if not curves:
        raise ValueError("Missing mask")
    edge = (max(curves, key=len)[:, 0, :] + 0.5) * np.divide(
        size, mask.shape[::-1]
    ) - 0.5
    edge = edge[edge[:, 1] < cut]
    if (
        len(edge) < 20
        or np.any(edge[:, 1] < size[1] / mask.shape[0])
        or np.any(
            np.minimum(edge[:, 0], size[0] - 1 - edge[:, 0]) < size[0] / mask.shape[1]
        )
    ):
        raise ValueError("Missing or clipped upper outline")
    return edge


class Frontier:
    """Upper supports on camera pairs with usable triangulation.

    length converts the angular discrepancy to separation near a shared
    interior point. This is a comparable projected miss in the chosen
    scale gauge, not a physical measurement of the skull.
    """

    def __init__(self, shapes, edges, focal, *, pivot, up=(0.0, 1.0, 0.0)):
        self.views = tuple(shapes)
        self.pivot = np.asarray(pivot, float)
        self.up = unit(np.asarray(up, float))
        if (
            len(shapes) < 2
            or set(shapes) != set(edges)
            or not 50 < focal < 1.0e9
            or self.up.shape != (3,)
            or self.pivot.shape != (3,)
            or not np.isfinite(self.pivot).all()
        ):
            raise ValueError("Check cameras and interior point")
        self.focal = float(focal)
        self.mid = (np.array([shapes[k] for k in self.views], float) - 1) * 0.5
        hull = []
        for k in self.views:
            xy = np.asarray(edges[k])
            if (
                xy.ndim != 2
                or xy.shape[1] != 2
                or len(xy) < 5
                or not np.isfinite(xy).all()
                or np.any(xy < 0)
                or np.any(xy >= shapes[k])
            ):
                raise ValueError("Check silhouette points")
            points = cv2.convexHull(xy.astype("f"))[:, 0].astype(float)
            if len(points) < 3:
                raise ValueError("Degenerate outline")
            hull.append(points)
        width = max(map(len, hull))
        self.pts = np.array(
            [np.pad(p, ((0, width - len(p)), (0, 0)), mode="edge") for p in hull]
        )
        local = (self.pts - self.mid[:, None, :]) * [1, -1] / self.focal
        self.ray = np.concatenate([local, -np.ones(local.shape[:2] + (1,))], axis=2)
        self.first, self.second = np.array(list(combinations(range(len(shapes)), 2))).T

    def support(self, rot, center, *, select=None):
        """Centres are optical centres in world coordinates, not image offsets."""
        m = len(self.views)
        if (
            rot.shape != (m, 3, 3)
            or center.shape != (m, 3)
            or not np.isfinite(rot).all()
        ):
            raise ValueError("Check camera batch")
        a, b = self.first, self.second
        if select is not None:
            a, b = a[select], b[select]
        axis = unit(center[b] - center[a])
        v = self.pivot - center[a]
        base = v - (v * axis).sum(1, keepdims=True) * axis
        length = np.linalg.norm(base, axis=1)
        u = base / np.maximum(length[:, None], 1.0e-8)
        up = np.cross(u, axis)
        up[up @ self.up < 0] *= -1
        rays = self.ray @ rot

        def extreme(ii):
            r = rays[ii]
            front = (r @ u[..., None])[:, :, 0]
            slope = (r @ up[..., None])[:, :, 0] / np.maximum(0.04, front)
            hit = np.argmax(slope, axis=1)
            p = self.pts[ii, hit]
            return np.max(slope, axis=1), p, np.min(front, axis=1)

        x, p, mx = extreme(a)
        y, q, my = extreme(b)
        return dict(
            error=length * (x - y),
            supports=length[:, None] * np.column_stack([x, y]),
            distance=length,
            vertical=up @ self.up,
            valid=(np.minimum(mx, my) > 0.04) & (length > 1.0e-6),
            a=p,
            b=q,
        )

    def evaluate(self, cams):
        if set(cams) != set(self.views):
            raise ValueError("Different cameras")
        centers = []
        rotations = []
        for i, k in enumerate(self.views):
            c = cams[k]
            if (
                c.inverse <= 0
                or abs(c.focal / c.inverse - self.focal) > 1.0e-4
                or not np.allclose(c.center, self.mid[i])
            ):
                raise ValueError("Check principal point and focal length")
            rotations.append(c.R)
            centers.append(c.origin + c.R[2] / c.inverse)
        return self.support(np.array(rotations), np.array(centers))


def clearance(cams, masks, edges, pivot, *, span=(-240.0, 100.0), spacing=0.5):
    """Best worst signed silhouette margin along each bounded reference ray.

    Negative is outside. Scores depend on ray extent and grid spacing.
    Project in row batches instead of allocating a dense volume.
    """
    if (
        len(cams) < 2
        or set(cams) != set(masks)
        or set(cams) != set(edges)
        or not 0.1 <= spacing <= 4
        or not 1 <= span[1] - span[0] <= 800
        or np.shape(pivot) != (3,)
        or not np.isfinite(pivot).all()
    ):
        raise ValueError("Check visual hull request")
    fields = {}
    for k, c in cams.items():
        f = masks[k]
        if f.ndim != 2 or f.dtype != bool or not f.any() or f.all():
            raise ValueError("Check silhouette")
        scale = c.size / f.shape[::-1]
        if abs(scale[1] - scale[0]) > 0.01 * scale[0]:
            raise ValueError("Different pixel aspect")

        def edt(a):
            return cv2.distanceTransform(
                a.astype("B"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )

        # Shift pixel-centre distances half a cell to the transition.
        values = edt(f) - edt(~f)
        values -= np.sign(values) * 0.5
        fields[k] = values * (float(scale[0]) / c.focal)
    results = {}
    for k, c in cams.items():
        edge = edges[k]
        if (
            edge.ndim != 2
            or edge.shape[1] != 2
            or not len(edge)
            or not np.isfinite(edge).all()
        ):
            raise ValueError("Empty contour")
        z = np.arange(*span, spacing) + c.project(np.asarray(pivot))[2]
        if z.max() * c.inverse >= 0.95:
            raise ValueError("Invalid ray span")
        hits = []
        for begin in range(0, len(edge), 64):
            sample = edge[begin : begin + 64]
            xy = np.broadcast_to(sample[:, None], (len(sample), len(z), 2))
            xyz = c.back(
                np.concatenate(
                    [xy, np.broadcast_to(z, xy.shape[:2])[..., None]], axis=-1
                )
            )
            s = np.full(xy.shape[:2], np.inf, dtype=np.float32)
            for view, other in cams.items():
                if view == k:
                    continue
                q = other.project(xyz)
                if (q[..., 2] * other.inverse > 0.95).any():
                    raise ValueError("Invalid ray projection")
                uv = (q[:, :, :2] + 0.5) * (masks[view].shape[::-1] / other.size) - 0.5
                margin = cv2.remap(
                    fields[view],
                    uv.astype("f"),
                    None,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=-500.0,
                )
                np.minimum(s, margin, out=s)
            j = s.argmax(1)
            hits.append(np.column_stack([s.max(1), z[j], (j == 0) | (j == len(z) - 1)]))
        results[k] = np.vstack(hits)
    return results
