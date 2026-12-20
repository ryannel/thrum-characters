"""Move corresponding boundaries of high curvature as coherent 3D curves.

No image is resampled into another projection. An observation constrains
motion across a line in its own camera. Motion along that line is ambiguous.
"""

from typing import NamedTuple
import cv2
import numpy as np
from scipy.spatial import cKDTree
from base import unit, ramp
from depth.shell.screen import differential, lowpass
from depth.shell.normal_fit import scalar


class Lines(NamedTuple):
    xy: np.ndarray
    axis: np.ndarray
    change: np.ndarray
    center: np.ndarray
    response: np.ndarray
    weights: np.ndarray
    depth: np.ndarray


def find(field, valid, depth, sigma, *, minimum, high):
    """Oriented gradient maxima with signed 3D change across each boundary."""
    blurred = lowpass(field, valid, sigma)
    dx, dy = [
        cv2.Sobel(blurred, cv2.CV_32F, i, 1 - i, scale=0.125 * sigma) for i in (1, 0)
    ]
    from depth.shell.match import dot

    a, b, d = dot(dx, dx), dot(dx, dy), dot(dy, dy)
    r = np.hypot(a - d, 2 * b)
    val = np.sqrt(np.maximum(0.0, 0.5 * (a + d + r)))
    support = cv2.GaussianBlur(np.float32(valid), (0, 0), sigma)

    def peaks(shape):
        return val == cv2.dilate(val, np.ones(shape, "uint8"))

    keep = (
        valid
        & (support > 0.974)
        & (val > minimum)
        & np.where(a > d, peaks((1, 3)), peaks((3, 1)))
    )
    y, x = np.nonzero(keep)
    q = np.column_stack([x, y]).astype("f")
    if len(q) == 0:
        return None
    phi = 0.5 * np.arctan2(2 * b[y, x], a[y, x] - d[y, x])
    direction = np.column_stack([np.cos(phi), np.sin(phi)])
    tangency = unit(dx[y, x] * direction[:, :1] + dy[y, x] * direction[:, 1:])

    def samples(image, step):
        # remap() has a signed-short size limit on long columns.
        coords = np.ascontiguousarray(q + step * direction, dtype="f")
        return np.concatenate(
            [
                cv2.remap(image, pts[:, None], None, cv2.INTER_LINEAR)[:, 0]
                for pts in np.array_split(coords, 1 + len(q) // 30000)
            ]
        )

    left, right = samples(val, -1), samples(val, 1)
    response = val[y, x]
    t = (0.5 * (right - left)) / np.maximum(2 * response - left - right, 0.00001)
    q += np.clip(t, -0.6, 0.6)[:, None] * direction
    mean = unit(samples(blurred, 0))
    coherence = r[y, x] / np.maximum(a[y, x] + d[y, x], 1.0e-7)
    weight = (
        ramp(minimum, high, response)
        * np.max(abs(direction), axis=1)
        * ramp(0.03, 0.74, coherence)
    )
    # Material ray belonging to the foreground. Do not average ranges
    # across edges to place samples inside empty space.
    z = depth[y, x]
    return Lines(q, direction, tangency, mean, response, weight, z)


def lookup(a, b, size, orient, facing, contrast):
    """Unsigned 2D tangent and signed change. Reversing both is equivalent."""

    def descriptor(p, sign):
        return np.column_stack(
            (
                p.xy / size,
                sign * p.axis * orient,
                sign * p.change * facing,
                p.center * facing,
                np.log(np.maximum(0.001, p.response)) * contrast,
            )
        )

    data = np.concatenate([descriptor(b, 1.0), descriptor(b, -1.0)])
    _, idx = cKDTree(data).query(descriptor(a, 1.0))
    return idx % len(b.xy)


def measurements(
    current,
    target,
    visible,
    measured,
    d,
    z,
    c,
    span,
    *,
    sigma=0.021,
    minimum=0.087,
    high=0.24,
    reach=0.142,
    orient=0.048,
    facing=0.045,
    contrast=0.023,
    limit=0.116,
    thickness=0.056,
    depth_tolerance=0.22,
):
    size = span * c.scale
    rad = max(0.74, sigma * size)
    a = find(current, visible, d, rad, minimum=minimum, high=high)
    b = find(target, measured, z, rad, minimum=minimum, high=high)
    if a is None or b is None:
        return
    f = lookup(a, b, size, orient, facing, contrast)
    r = lookup(b, a, size, orient, facing, contrast)
    i = np.r_[np.arange(len(f)), r]
    j = np.r_[f, np.arange(len(r))]
    e = scalar(a.axis[i], b.axis[j])
    sign = np.where(e > 0, 1.0, -1.0)
    change = scalar(a.change[i], b.change[j]) * sign
    agreement = ramp(0.32, 0.85, abs(e)) * ramp(0.07, 0.84, change)
    confidence = np.sqrt(a.weights[i] * b.weights[j])
    gap = b.xy[j] - a.xy[i]
    proximity = np.exp(-0.5 * scalar(gap, gap) / (reach * size) ** 2)
    layer = np.hypot(1.0, (a.depth[i] - b.depth[j]) / (depth_tolerance * span))
    weight = 0.5 * agreement * confidence * proximity / (c.scale * layer)
    mask = weight * c.scale > 0.012
    if not mask.any():
        return
    normal = unit(a.axis[i] + b.axis[j] * sign[:, None])
    shift = limit * span * np.tanh(scalar(gap, normal) / (size * limit))
    q = np.column_stack([a.xy[i], a.depth[i]])[mask]
    u, v, ray = differential(c, q)
    axis = (normal[mask, :1] * u + normal[mask, 1:] * v) / c.scale
    p = c.unproject(q)
    yield p, axis, shift[mask], weight[mask]
    if thickness:
        yield (p - thickness * span * ray, axis, shift[mask], 0.43 * weight[mask])
