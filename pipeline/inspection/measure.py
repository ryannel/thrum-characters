"""Camera-scale calibration and independent evidence of motion."""

from dataclasses import dataclass
import cv2
import numpy as np
from inspection.projection import unit


@dataclass
class Reading:
    normal: np.ndarray
    z: np.ndarray
    valid: np.ndarray
    pitch: float


def field(plane, warp, size, direction, points):
    """Sample a reading on the common plate, with positive z toward camera.

    The point map carries a free distance and focal gauge. Estimate horizontal
    scale on a central baseline then convert to the registered subject scale.
    A later common, fixed skull patch supplies one additive range offset.
    """
    if (
        points.ndim != 3
        or points.shape[-1] != 3
        or points.shape != direction.shape
        or not np.isfinite(points).all()
        or not np.isfinite(direction).all()
    ):
        raise ValueError("Check normal and point data")
    h, w = points.shape[:2]
    base = int(round(0.15625 * w))
    left = slice(round(w * 0.36), round(w * 0.48))
    strip = points[round(0.235 * h) : round(0.475 * h)]
    pairs = strip[:, left]
    other = strip[:, slice(left.start + base, left.stop + base)]
    good = (pairs[:, :, 2] > 0) & (other[:, :, 2] > 0)
    if good.mean() < 0.6:
        raise ValueError("Insufficient depth support")
    pitch = float(np.median((other[..., 0] - pairs[..., 0])[good]) / base)
    if not 1.0e-6 < pitch < 0.1:
        raise ValueError("Check horizontal point-map gauge")
    scale = np.sqrt(np.linalg.det(warp[:, :2]))
    if not 0.6 < scale < 1.6:
        raise ValueError("Check image registration")
    factors = np.divide(size, [w, h])
    matrix = warp[:, :2] * factors
    translation = warp[:, :2] @ (0.5 * factors - 0.5) + warp[:, 2]
    m = np.column_stack([matrix * (plane.pitch / plane.step), plane.uv(translation)])

    def reproject(x):
        return cv2.warpAffine(x.astype("f"), m, plane.size, flags=cv2.INTER_LINEAR)

    n = unit(reproject(direction))
    roll = warp[:, :2] * [[1.0, -1.0], [-1.0, 1.0]] / scale
    n[:, :, :2] = n[:, :, :2] @ roll.T
    z = reproject(points[:, :, 2])
    valid = (z > 0) & (n[..., 2] > 0.19)
    z *= -(plane.pitch * factors[0] * scale / pitch)
    return Reading(n, z, valid, pitch)


def blur(x, valid, sigma):
    def sm(v):
        return cv2.GaussianBlur(v.astype("f"), (0, 0), sigma)

    if x.ndim == 3:
        valid = valid[..., None]
    weight = sm(valid)
    return sm(valid * x) / np.maximum(
        0.001, weight[..., None] if x.ndim == 3 else weight
    )


def frames(plane, first, second, anchor, sigma):
    good = first.valid & second.valid
    selected = good & anchor
    if selected.sum() < 70 or selected.sum() < 0.28 * anchor.sum():
        raise ValueError("Missing range anchor")
    spread = max(0.3, sigma / plane.step)

    def single(a):
        return (unit(blur(a.normal, a.valid, spread)), blur(a.z, a.valid, spread))

    a, x = single(first)
    b, y = single(second)
    dz = y - x
    offset = float(np.median(dz[selected]))
    dz -= offset
    stable = float(np.median(abs(dz[selected])))
    return dict(
        n0=a, n1=b, last_z=y, dz=dz, dn=b - a, ok=good, offset=offset, base_mad=stable
    )


def chord(x):
    return np.rad2deg(
        2 * np.arcsin(np.clip(np.linalg.norm(x, axis=-1) * 0.5, 0.0, 1.0))
    )


def support(ok, step, margin=0.85):
    return cv2.distanceTransform(ok.astype("u1"), cv2.DIST_L2, 5) * step > margin


def slope_magnitude(x):
    # First-order stress test for a registration offset along the steeper
    # surface direction. Use the Frobenius bound for vector fields.
    a, b = np.gradient(x, axis=(0, 1))
    e = a * a + b * b
    return np.sqrt(e.sum(-1) if e.ndim == 3 else e)


def delta(plane, reference, model, anchor, sigma=0.8, registration=0.35):
    """Two estimates and a separate mesh pair. Keep direction and uncertainty."""
    if len(reference) != 2:
        raise ValueError("Require repeated readings")
    a, b = (frames(plane, *r, anchor, sigma) for r in reference)
    m = frames(plane, *model, anchor, sigma)
    n = (a["dn"] + b["dn"]) * 0.5
    z = (a["dz"] + b["dz"]) * 0.5
    ok = support(a["ok"] & b["ok"] & m["ok"], plane.step, 1.3 * sigma)
    n0 = unit(a["n0"] + b["n0"])
    mismatch = chord(m["n0"] - n0)
    overlap = ok & (mismatch < 39.0) & (n0[:, :, 2] > 0.36) & (m["n0"][:, :, 2] > 0.36)
    guard_n = chord(a["dn"] - b["dn"]) * 0.5
    guard_z = abs(a["dz"] - b["dz"]) * 0.5
    if not np.isfinite(registration) or registration < 0:
        raise ValueError("Check alignment error")
    scale = registration / plane.step
    sensitive_n = np.rad2deg(scale * slope_magnitude((a["n1"] + b["n1"]) * 0.5))
    sensitive_z = scale * slope_magnitude((a["last_z"] + b["last_z"]) * 0.5)
    return dict(
        stress_normal=sensitive_n,
        stress_z=sensitive_z,
        ref_normal=n,
        mesh_normal=m["dn"],
        ref_z=z,
        mesh_z=m["dz"],
        noise_normal=guard_n,
        noise_z=guard_z,
        rest_normal=mismatch,
        overlap=overlap,
        ok=ok,
        source_ok=support(a["ok"] & b["ok"], plane.step, 1.3 * sigma),
        mesh_ok=support(m["ok"], plane.step, 1.3 * sigma),
        anchor_mad=[v["base_mad"] for v in (a, b, m)],
        offsets=[v["offset"] for v in (a, b, m)],
    )
