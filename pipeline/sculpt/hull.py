"""Fit a field of signed outline distances, with explicit disagreement policies."""

import cv2
import numpy as np
from scipy import ndimage, sparse
from skimage.measure import marching_cubes
from .surface import Surface


def distances(view):
    mask = view.foreground.astype("uint8")
    return (
        cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    ) / np.float32(view.camera.scale)


def sample_grid(views, bounds, step, rank=0, protect=()):
    """rank 0 = strict intersection. Higher ranks forgive that many contradictions."""
    if not 0 <= rank < len(views) or not set(protect) <= {v.name for v in views}:
        raise ValueError("Invalid silhouette policy")
    axes = [
        np.arange(-round(b / step), round(b / step) + 1, dtype="f") * step
        for b in bounds
    ]
    x, y, z = (
        a.reshape([len(a) if j == i else 1 for j in range(3)])
        for i, a in enumerate(axes)
    )
    field = np.empty(tuple(map(len, axes)), "f")
    maps = [distances(o) for o in views]
    for start in range(0, len(x), 12):
        slab = field[start : start + 12]
        planes = np.empty((len(views), *slab.shape), "f")
        for k, (o, dist) in enumerate(zip(views, maps, strict=True)):
            cam = o.camera

            def coords(row, sign):
                a, b, c = (cam.R[row] * sign * cam.scale).astype("f")
                q = (
                    a * x[start : start + 12]
                    + b * y
                    + c * z
                    + np.float32(cam.offset[row])
                )
                return q.reshape(len(slab) * len(axes[1]), -1)

            planes[k] = cv2.remap(
                dist,
                coords(0, 1),
                coords(1, -1),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=-10,
            ).reshape(slab.shape)
        if rank:
            slab[:] = np.partition(planes, rank, axis=0)[rank]
            for k, view in enumerate(views):
                if view.name in protect:
                    np.minimum(slab, planes[k], out=slab)
        else:
            slab[:] = planes.min(0)
    return axes, field


def extract(axes, field, step, smooth=2, min_voxels=6, constraint=None):
    """Separate the inferred surface of a supplied solid or cut from the outline fit."""
    prior = np.zeros_like(field, dtype=np.uint8)
    if constraint:
        field, prior = constraint(np.ix_(*axes), field.copy())
    # Break ties at grid nodes. Exactly zero samples can otherwise collapse
    # triangles and leave orphan vertices when Lewiner removes degeneracies.
    field = np.where(abs(field) < step * 0.005, step * 0.005, field).astype("f")
    labels, count = ndimage.label(field > 0)
    tiny = np.bincount(labels.ravel()) < min_voxels
    field[tiny[labels]] = -step
    clipped = sum(int((np.take(field, [0, -1], axis=i) > 0).sum()) for i in range(3))
    if clipped:
        raise ValueError(f"Increase bounds: {clipped} occupied boundary samples")
    if not np.any(field > 0):
        raise ValueError("No common volume")
    v, t, _, _ = marching_cubes(
        field, level=0, gradient_direction="ascent", allow_degenerate=False
    )
    used, t = np.unique(t, return_inverse=True)
    v = v[used]
    part = ndimage.map_coordinates(ndimage.maximum_filter(prior, size=3), v.T, order=0)
    mesh = Surface(v.astype(float) * step + [a[0] for a in axes], t.astype(int), part)
    if smooth:
        a = mesh.adjacency()
        avg = sparse.diags(1 / np.asarray(a.sum(1)).ravel()) @ a
        for _ in range(smooth):
            mesh.xyz += 0.48 * (avg @ mesh.xyz - mesh.xyz)
    return mesh, dict(
        removedIslands=int(tiny[1:].sum()), grid=list(field.shape), step=step
    )
