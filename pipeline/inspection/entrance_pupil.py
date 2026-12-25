"""Use the visible cornea as a window into the iris. Keep tissue occlusion."""

from dataclasses import replace
import numpy as np
from inspection.projection import draw
from harness.entrance import domes
from raster import raster


def seat(mesh, v, amount):
    if not 0.0 <= amount <= 2.5:
        raise ValueError("Check globe shift")
    points, caps = domes(mesh, v)
    ids = np.unique(mesh.tri[(mesh.part >= 2) & (mesh.part <= 4)])
    updated = {}
    for s, cap in caps.items():
        group = ids[(v[ids, 0] > 0) == (s == "L")]
        vec = amount * cap.axes[2]
        points[group] -= vec
        updated[s] = replace(cap, center=cap.center - vec)
    return points, updated


def sample(cap, camera, plane, indices):
    i, j = indices
    pixels = plane.center + (np.c_[j, i] - (np.array(plane.size) - 1.0) * 0.5) * (
        plane.step / plane.pitch
    )
    return cap.sample(camera, pixels)


def measured(camera, plane, mesh, v, side, cap=None):
    """Project exactly one eye. A hidden part never contributes to its area."""
    screen = draw(camera, plane, v, mesh.tri, mesh.part)
    is_eye = (mesh.part >= 2) & (mesh.part <= 4)
    matching = (v[mesh.tri[:, 0], 0] > 0) == (side == "L")
    raw = screen.part.copy()
    inside = (raw >= 2) & (raw <= 4)
    if np.any(~matching[screen.hit[inside]]):
        raise ValueError("The other eye entered this crop")
    through = (raw == 3) | (raw == 4)
    pixels = np.where(through)
    triangles = mesh.tri[is_eye & matching]
    x = plane.clip(camera.project(v))
    full = raster(x, triangles, *plane.size)[0] >= 0
    if np.any(inside & ~full):
        raise ValueError("An occluded pixel survived")
    if cap is None:
        return screen, full, through, None
    pupil, rays = sample(cap, camera, plane, pixels)
    seen = raw.copy()
    seen[pixels] = np.where(pupil, 4, 3)
    return replace(screen, part=seen), full, through, rays


def width(mask, step):
    if mask.ndim != 2 or mask.dtype != bool or not 0.01 <= step <= 0.4:
        raise ValueError("Check aperture samples")
    ij = np.column_stack(np.where(mask))
    if len(ij) < 4:
        return None
    d = step * np.sqrt(
        np.maximum(np.linalg.eigvalsh(np.cov(ij.T, bias=True)), 0.0) * 16.0
    )
    return (
        dict(short=float(d[0]), long=float(d[1]), ratio=float(d[0] / d[1]))
        if d[1] > 0
        else None
    )


def compare(probe, frame, globe, step):
    from inspection.pupil_anchor import compare as original

    result = original(probe, frame.part, globe, step)
    if probe["status"] != "supported":
        return result
    expected = probe["area"]
    hits = frame.part == 4
    result.update(
        target_area=expected,
        delta_area=result["pupil_mm2"] - expected,
        covered=float(np.sum((frame.part == 3) | hits) * step**2),
        ellipse=width(hits, step),
    )
    return result
