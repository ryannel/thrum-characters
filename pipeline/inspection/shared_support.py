"""Bounds on the possibility of one 3D point explaining several image regions.

The caller supplies observed pixel centres in the first view and allowed
pixel cells in all others. This is a joint visibility test. A nonzero
lower bound can mean occlusion. It does not imply the images are wrong.
"""

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from harness.stage import invert


@dataclass(frozen=True)
class Bound:
    lower: np.ndarray
    upper: np.ndarray
    nearest: np.ndarray
    speed: np.ndarray
    individual: np.ndarray


def probe(source, xy, images, center, radius, *, spacing=0.125, batch=64):
    """Bound the minimum worst distance along each ray in target-plane units.

    Pixel cells extend half a pixel along each image axis. A centre is
    attainable. Subtract the half diagonal for a conservative lower bound.
    The projected speed of a 3D line in front of a pinhole is a fixed
    vector divided by a squared linear function. Its maximum magnitude
    occurs at one endpoint. Subtract an additional half grid spacing
    times that maximum to cover every point between samples.
    """
    if (
        np.shape(center) != (3,)
        or not np.isfinite(center).all()
        or not images
        or not np.isfinite([radius, spacing]).all()
        or not 1 <= radius / spacing <= 1.0e4
        or radius <= 0
        or spacing <= 0
        or type(batch) != int
        or not 1 <= batch <= 256
    ):
        raise ValueError("Check search interval and sampling")
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("Expected finite source coordinates")
    sensors = []
    for frame, region, step in images:
        if (
            region.ndim != 2
            or region.dtype != bool
            or not np.isfinite(step)
            or step <= 0
            or not region.any()
        ):
            raise ValueError("Need a nonempty support on each view")
        sensors.append(
            (frame, cKDTree(np.column_stack(np.nonzero(region))[:, ::-1]), step)
        )
    p, d = source.rays(xy)
    origin = p + np.sum((center - p) * d, axis=1, keepdims=True) * d
    u = np.linspace(-radius, radius, int(np.ceil(2 * radius / spacing)) + 1)
    stroke = abs(u[1] - u[0])
    records = []
    for i in range(0, len(xy), batch):
        v = d[i : i + batch]
        x = origin[i : i + batch, None] + u[None, :, None] * v[:, None]
        high = []
        low = []
        speed = []
        for frame, tree, step in sensors:
            q = frame.project(x.reshape(-1, 3))
            cost = tree.query(q)[0].reshape(x.shape[:2]) * step
            diff = frame.lens.differential(x[:, [0, -1]])
            local = invert(frame.affine)[:, :2]
            slopes = np.einsum("ab,njbc,nc->nja", local, diff, v)
            rate = step * np.max(np.linalg.norm(slopes, axis=2), axis=1)
            speed.append(rate)
            high.append(cost)
            low.append(
                np.maximum(
                    0.0, cost - step * np.sqrt(0.5) - rate[:, None] * stroke * 0.5
                )
            )
        hard = np.maximum.reduce(high)
        easy = np.maximum.reduce(low)
        eye = np.arange(len(x))
        index = hard.argmin(1)
        records.append(
            (
                easy.min(1),
                hard[eye, index],
                x[eye, index],
                np.column_stack(speed),
                np.column_stack([a.min(1) for a in low]),
            )
        )
    return Bound(*(np.concatenate(t) for t in zip(*records, strict=True)))
