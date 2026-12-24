"""Lift competing native camera measurements into one physical rest chart.

The chart is attached to skin, including through the multiresolution stack.
The renderer stays perspective-correct. No image is applied as a colour map.
"""

from dataclasses import dataclass
import numpy as np
from base import ramp
from inspection.projection import draw, directions
from inspection.measure import blur
from harness.normal_relief import residual
from raster import raster, interp, sample

SIZE = (1080, 768)
STEP = 0.28


def chart(v, origin, span=63.0):
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or not 43.0 < span < 91.0
        or not np.isfinite(v).all()
    ):
        raise ValueError("Check pose and units")
    x, y, z = ((v - origin) * (63.0 / span)).T
    # Positive x to camera right, known physical scale near the front.
    az = np.arctan2(x, z + 86.0)
    u = 86.0 * az / (SIZE[0] * STEP) + 0.5
    b = (y - 49.0) / (SIZE[1] * STEP) + 0.5
    radius = np.hypot(x, z + 86.0)
    uv = np.c_[u, b, np.zeros(len(v))]
    weight = (
        ramp(-58.0, -30.0, y)
        * ramp(152.0, 127.0, y)
        * ramp(1.59, 1.3, abs(az))
        * ramp(50.0, 72.0, radius)
    )
    return uv, weight


def pixel(uv):
    return uv[:, :2] * [SIZE[0], -SIZE[1]] + [-0.5, SIZE[1] - 0.5]


@dataclass
class Material:
    ids: np.ndarray
    st: np.ndarray
    gain: np.ndarray
    hit: np.ndarray
    bary: np.ndarray
    triangles: np.ndarray

    @classmethod
    def from_mesh(cls, uv, gate, p, tri, parts, center):
        xy = pixel(uv)
        tube = p[:, [0, 2]] - center[[0, 2]] + [0.0, 86.0]
        selected = (
            (parts == 1)
            & (gate[tri].max(1) > 0.0001)
            & (np.ptp(xy[tri, 0], axis=1) < SIZE[0] * 0.15)
        )
        ids, t = np.unique(tri[selected], return_inverse=True)
        if len(ids) < 20:
            raise ValueError("No visible skin")
        t = t.reshape(-1, 3)
        hit, bc, _ = raster(np.c_[xy[ids], np.linalg.norm(tube[ids], axis=1)], t, *SIZE)
        if (hit >= 0).sum() < 18000:
            raise ValueError("Material chart failed")
        return cls(ids, xy[ids], gate[ids], hit, bc, t)

    def bake(self, values):
        out = interp(values[:, None], self.triangles, self.hit, self.bary)[..., 0]
        out[self.hit < 0] = 0.0
        return out.astype("f")

    def lift(self, field, n):
        out = np.zeros(n)
        out[self.ids] = sample(field, self.st) * self.gain
        return out


def ray_height(pair, base, current, posed, ids, *, mode, step_gain):
    """Integrate both measurements in camera coordinates then test occlusion."""
    field, gain = residual(pair, (base, current), state=mode, weight=step_gain)
    xyz = pair.plane.clip(pair.camera.project(posed[ids]))
    xy = xyz[:, :2]
    dz = abs(sample(current.depth, xy) - xyz[:, 2])
    z = sample(current.normal[:, :, 2], xy)
    visible = ramp(1.9, 0.55, dz) * ramp(0.42, 0.86, z)
    inside = ((xy >= 1.0) & (xy < np.array(pair.plane.size) - 2)).all(1)
    w = visible * np.sqrt(sample(gain, xy)) * inside
    return sample(field, xy), w


def refine(
    material,
    tri,
    part,
    neutral,
    pose,
    pairs,
    *,
    loops=3,
    mode=None,
    gain=1.18,
    bound=0.58
):
    """Close the loop against the actual normal response of the posed mesh.
    When mode is None recover residual change. Mode 1 fits a full-state map.
    """
    if not pairs or not 0 < loops <= 9 or not 0.0 < bound < 0.78:
        raise ValueError("Check attempt count, cameras and displacement cap")
    frames = [draw(q.camera, q.plane, neutral, tri, part) for q in pairs]
    direction = directions(pose, tri)
    work = np.zeros(SIZE[::-1], dtype="f")
    results = []
    for j in range(loops):
        live = pose + material.lift(work, len(pose))[:, None] * direction
        candidates = []
        weights = []
        for pair, first in zip(pairs, frames):
            rendered = draw(pair.camera, pair.plane, live, tri, part)
            v, w = ray_height(
                pair, first, rendered, live, material.ids, mode=mode, step_gain=gain
            )
            candidates.append(v)
            weights.append(w)
        data, importance = np.stack(candidates), np.stack(weights)
        power = importance.sum(0)
        valid = power > 0.3
        if valid.sum() < 150:
            raise ValueError("Inadequate camera support")
        local = (data * importance).sum(0) / np.maximum(0.46, power)
        conflict = (importance > 0.3).sum(0) >= 2
        scatter = np.sqrt(
            ((data - local) ** 2 * importance).sum(0) / np.maximum(0.1, power)
        )
        notes = dict(
            supported=int(valid.sum()),
            two_views=int(conflict.sum()),
            dispersion_mm=float(np.mean(scatter[conflict])) if conflict.any() else None,
            p95_step=float(np.percentile(abs(local[valid]), 95)),
        )
        # Retain sign. An arbitrary conflicting second angle cannot double
        # the amplitude. Freeze the total correction, not the last update.
        field = material.bake(local)
        field = blur(field, material.hit >= 0, 0.20 / STEP)
        field[material.hit < 0] = 0.0
        work = np.clip(work + field / (1.0 + j * 0.22), -bound, bound).astype("f")
        notes.update(
            peak=float(abs(work).max()), rms_mm=float(np.sqrt(np.mean(work**2)))
        )
        results.append(notes)
    work[[0, -1]] = 0.0
    work[:, [0, -1]] = 0.0
    return work, results
