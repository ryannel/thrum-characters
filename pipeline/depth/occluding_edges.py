"""Preserve measured occlusion steps in a calibrated range image.

A smoothing kernel straddling a depth jump creates a ramp that appears
as a wall when seen along the edge. Locate the transition in the original
range samples. Continue the two measured tangent fields independently.
The input data, visibility masks and camera positions never move.
"""

import cv2
import numpy as np
from scipy import ndimage as ndi

from base import ramp, unit
from raster import sample
from .membrane import solve
from .occlusion import Shadow
from .overlap import slope_map
from .palette import reliable
from .reconcile import EDGES


def restore(camera, z, raw, mask, normal, span, *, blur_fraction=0.006, extend_clipped=False):
    """Undo cross-edge blur only where the original range shows two layers.

    The decoding blur is specified in physical units. Two pixels with
    extremely different ranges need not belong to separate surfaces, so
    reject linear ramps and require support along an extended edge.
    """
    good = reliable(raw, mask)
    empty = np.zeros_like(mask, bool)
    if not good.any():
        return z, empty
    pitch = camera.scale
    sigma = max(1.0, pitch * span * blur_fraction)
    radius = max(2, round(2 * sigma))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    nearest = ndi.distance_transform_edt(~good, return_distances=False, return_indices=True)
    source = cv2.medianBlur(np.float32(raw[tuple(nearest)]), 3)
    del nearest
    lo = cv2.erode(np.where(good, source, np.float32(np.inf)), kernel)
    hi = cv2.dilate(np.where(good, source, np.float32(-np.inf)), kernel)
    original_separation = pitch * (np.where(good, hi, 0.0) - np.where(good, lo, 0.0)) / (2 * radius)
    original_side = source >= np.where(good, hi, 0.0) * 0.5 + np.where(good, lo, 0.0) * 0.5

    # Retain this controlled alternative for clipped support. Extrapolating
    # a layer can reduce a thin spur in the third camera, but can also create
    # more gaps there. The standard transfer run uses measured support only.
    clipped = empty
    separation, side = original_separation, original_side
    if extend_clipped:
        # Estimate the two layers from local gated means. A lone mixed
        # foreground/matte value cannot move the interface to the far side.
        def pool(v):
            return cv2.boxFilter(
                np.float32(v),
                -1,
                (2 * radius + 1,) * 2,
                normalize=False,
                borderType=cv2.BORDER_CONSTANT,
            )

        support = pool(good)
        centre = pool(np.where(good, source, 0.0)) / np.maximum(1.0, support)
        low = good & (source < centre)
        high = good & ~low
        high_count = pool(high)
        low_count = support - high_count
        near = pool(np.where(high, source, 0.0)) / np.maximum(1.0, high_count)
        far = pool(np.where(low, source, 0.0)) / np.maximum(1.0, low_count)
        clipped = (support < (2 * radius + 1) ** 2) & (high_count > 0) & (low_count > 0)
        separation = np.where(clipped, pitch * (near - far) / (2 * radius), original_separation)
        side = np.where(clipped, source >= (near + far) * 0.5, original_side)

    dx, dy, incidence = slope_map(camera, z, normal, 0.20)
    boundary = empty.copy()
    extension = empty.copy()
    breaks = []
    for a, b in EDGES:
        change = source[b] - source[a]
        level = np.minimum(separation[a], separation[b])
        # Only a measured step can trigger restoration. Use the full
        # contrast here to avoid splitting continuous grazing planes.
        prev = np.minimum(original_separation[a], original_separation[b])
        transition = (
            good[a]
            & good[b]
            & (original_side[a] != original_side[b])
            & ((change > 0) == original_side[b])
        )
        cut = transition & (abs(change) * pitch > np.maximum(3.0, 1.5 * prev)) & (prev > 7.0)
        boundary[a] |= cut
        boundary[b] |= cut
        weak = (transition & (abs(change) * pitch > radius) & (prev > 3.5)) | cut
        if not extend_clipped:
            breaks.append(weak)
            continue
        sharp = (abs(change) * pitch > np.maximum(3.0, 1.5 * level)) & (level > 7.0)
        mixed = (side[a] != side[b]) & ((change > 0) == side[b])
        proposed = sharp & mixed & good[a] & good[b] & (clipped[a] | clipped[b])
        extension[a] |= proposed
        extension[b] |= proposed
        # Continue a detected interface through an unobserved one-pixel
        # rim. Closing a hole in the depth sample must not connect layers.
        breaks.append(np.where((level > 3.5) & (clipped[a] | clipped[b]), side[a] != side[b], weak))
    if not boundary.any():
        return z, empty

    # A clipped window alone cannot start a break. It may extend one
    # supported by adjacent full-contrast range samples.
    boundary |= extension & (cv2.dilate(np.uint8(boundary), kernel) > 0)
    # Ignore isolated palette errors, including those near the silhouette.
    expanded = cv2.dilate(np.uint8(boundary), np.ones((3, 3), "uint8"))
    _, label, stats, _ = cv2.connectedComponentsWithStats(expanded)
    keep = np.maximum(stats[:, 2], stats[:, 3]) >= 4 * sigma
    keep[0] = False
    boundary &= keep[label]
    if not boundary.any():
        return z, empty
    distance = cv2.distanceTransform(np.uint8(~boundary), cv2.DIST_L2, 5)
    free = mask & (distance <= 3.0 * sigma)
    gradients, links = [], []
    for (a, b), slope, cut in zip(EDGES, (dx, dy), breaks, strict=True):
        cos = np.minimum(incidence[a], incidence[b])
        gradients.append(0.5 * (slope[a] + slope[b]) * (0.25 + 0.75 * ramp(0.1, 0.45, cos)))
        links.append(mask[a] & mask[b] & ~cut & (free[a] | free[b]))
    fidelity = np.maximum(0.00001, ramp(sigma * 1.35, 3.0 * sigma, distance) / sigma**2)
    weight = np.where(free, fidelity, 1.0e3)
    restored = solve(z, weight, gradients, links, iterations=20)
    return np.where(free, restored, z), free


def split_patch(front, projector, shape, mesh, count, zone, *, max_slope=16.0):
    """Continue the rear layer in a single incoming pixel at an occlusion.

    Retain the old surface verbatim. Each proposal must still fit inside
    the exact first-view shadow. Keep the prior triangle on rejection.
    """
    q, t, n = mesh
    if len(t) == count or not zone.any():
        return mesh
    faces = t[count:]
    ids, inv = np.unique(faces.ravel(), return_inverse=True)
    clipped = inv.reshape(-1, 3)
    screen = projector.project(front.unproject(q[ids]))
    x, y = np.int32(np.rint(screen[:, :2])).T
    h, w = zone.shape
    use = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    use[use] = zone[y[use], x[use]]
    steep = np.ptp(screen[clipped, 2], axis=1) * projector.scale > max_slope
    candidates = np.flatnonzero(steep & np.any(use[clipped], axis=1))
    if not len(candidates):
        return mesh
    cells = screen[clipped[candidates]]
    cells[:, :, 2] = np.min(cells[:, :, 2], axis=1)[:, None]
    # Rear faces stored in front float32 coordinates project back a few
    # ulps away from a shared edge. Extend the detached footprint by that
    # rounding margin before testing it against the front.
    xy = cells[:, :, :2]
    reach = np.spacing(np.float32(max(*shape, *zone.shape))) * 4.0
    xy += reach * (xy - np.mean(xy, axis=1, keepdims=True))
    proposed = np.float32(front.project(projector.unproject(cells.reshape(-1, 3))))
    patches = np.arange(len(proposed), dtype=np.int32).reshape(-1, 3)
    blocked = Shadow(front, shape, q, t[:count]).test(proposed, patches)
    replace = candidates[~blocked]
    if not len(replace):
        return mesh
    # Preserve the sample order. Only replace faces, including attributes
    # of their previous sensor locations, to avoid a new normal boundary.
    new = t.copy()
    pos = proposed.reshape(-1, 3, 3)[~blocked].reshape(-1, 3)
    new[count + replace] = np.arange(len(pos)).reshape(-1, 3) + len(q)
    return np.vstack([q, pos]), new, np.vstack([n, n[faces[replace].ravel()]])


def continue_slope(cam, z, normal, mask, span, partner, other):
    """Continue measured tangents out to a silhouette visible in another view.

    Sample averaging can make the first pixel at a grazing edge slope
    outwards. A second camera sees a back-facing strip there. Only transport
    a slope when the observed normal points out through the silhouette and
    the displaced ray stays inside the other sensor's aperture.
    """
    pitch = cam.scale
    radius = max(2.0, 0.012 * pitch * span)
    dist = cv2.distanceTransform(np.uint8(mask), cv2.DIST_L2, 5)
    free = mask & (dist <= radius * 1.25)
    if not free.any():
        return z.copy()
    sigma = max(1.0, radius * 0.43)
    smooth = cv2.GaussianBlur(np.float32(mask), (0, 0), sigma)
    u = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    v = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    inward = (-normal[:, :, 0] * u + normal[:, :, 1] * v) / np.maximum(1.0e-5, np.hypot(u, v))
    dx, dy, incidence = slope_map(cam, z, unit(normal), 0.125)
    facing = ramp(0.20, 0.72, inward) * ramp(0.0, 0.50, 0.56 - incidence)
    factor = facing * free * (1.0 - ramp(0.3 * radius, 1.15 * radius, dist))
    if not factor.any():
        return z.copy()
    weight = np.where(free, np.float32(0.002) + ((1.0 - factor) / 1.5) ** 4, 1.0e4)
    gradients, links = [], []
    for (a, b), field in zip(EDGES, (dx, dy), strict=True):
        links.append(mask[a] & mask[b] & (free[a] | free[b]))
        target = 0.5 * (field[a] + field[b])
        correction = target - (z[b] - z[a])
        gradients.append(correction * np.maximum(factor[a], factor[b]))
    shift = solve(np.zeros_like(z), weight, gradients, links, iterations=25)
    y, x = np.nonzero(free & (abs(shift) * pitch > 0.004))
    out = z.copy()
    if not len(x):
        return out
    # Taper before either an actual break or a shared silhouette.
    before = partner.project(cam.unproject(np.c_[x, y, z[y, x]]))
    step = shift[y, x]
    after = partner.project(cam.unproject(np.c_[x, y, z[y, x] + step]))
    clearance = cv2.distanceTransform(np.uint8(other), cv2.DIST_L2, 5)
    start = sample(clearance, before[:, :2])
    end = sample(clearance, after[:, :2])
    margin = max(2.0, 0.012 * span * partner.scale)
    amount = ramp(1.0, margin, np.minimum(start, end))
    amount *= 1.0 - ramp(0.06, 0.12, abs(step) / span)
    out[y, x] += amount * step
    return out
