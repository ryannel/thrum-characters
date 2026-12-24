"""Visible material samples on calibrated oblique silhouettes."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from harness.silhouette_motion import studio_edge
import cv2


def outline(vertices, edges, lens, rows, sign):
    """Project the 3D edges exactly at the requested image rows.

    The nearest visible boundary is selected in screen space, independent
    of tessellated scanline width. Interpolate with perspective correction.
    """
    if sign not in (-1, 1) or rows.ndim != 1:
        raise ValueError("Check profile")
    p = lens.project(vertices)
    x, y, z = p.T
    if sign < 0:
        x = lens.size[0] - 1.0 - x
    a, b = edges.T
    swap = y[b] < y[a]
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    sort = np.argsort(rows)
    start, stop = [np.searchsorted(rows[sort], y[ids]) for ids in (a, b)]
    reps = stop - start
    jj = np.repeat(np.arange(len(a)), reps)
    ii = sort[np.repeat(start - np.cumsum(reps) + reps, reps) + np.arange(len(jj))]
    i, j = a[jj], b[jj]
    f = (rows[ii] - y[i]) / np.maximum(y[j] - y[i], 1.0e-9)
    proj = x[i] * (1.0 - f) + x[j] * f
    d = 1.0 - z * lens.inverse
    real = f * d[i] / ((1 - f) * d[j] + f * d[i])
    pts = vertices[i] + (vertices[j] - vertices[i]) * real[:, None]
    index = np.lexsort((-proj, ii))
    idx, first = np.unique(ii[index], return_index=True)
    valid = index[first]
    curve = np.full(len(rows), np.nan)
    xyz = np.full((len(rows), 3), np.nan)
    curve[idx] = proj[valid]
    xyz[idx] = pts[valid]
    return curve, xyz


def read_edges(rest, image, lens, pitch, warp, tip, sign):
    if sign not in (-1, 1):
        raise ValueError("Unknown orientation")
    moved = cv2.warpAffine(image, warp, tuple(lens.size))
    xy = lens.project(tip)[:2].copy()
    if sign < 0:
        rest = rest[:, ::-1].copy()
        moved = moved[:, ::-1].copy()
        xy[0] = lens.size[0] - 1 - xy[0]
    box = (
        np.r_[xy + [-104.0 / pitch, 8.0 / pitch], xy + [16.0 / pitch, 96.0 / pitch]]
        .round()
        .astype(int)
    )
    a = studio_edge(rest, box)
    b = studio_edge(moved, box)
    rows = box[1] + np.arange(len(a))
    use = np.isfinite(a) & np.isfinite(b)
    if np.mean(use) < 0.94:
        raise ValueError("Lost profile")
    return rows[use], a[use], b[use]


def silhouette_rows(
    rest, pos, edges, lens, pitch, sign, lines, *, gain=0.62, sampling=1.6
):
    scan, a, b = lines
    xy0, _ = outline(rest, edges, lens, scan, sign)
    xy1, xyz = outline(pos, edges, lens, scan, sign)
    ok = np.isfinite(xy0) & np.isfinite(xy1)
    if ok.mean() < 0.85:
        raise ValueError("Lost model outline")
    expected = xy0[ok] + b[ok] - a[ok]
    scan = scan[ok]
    xyz = xyz[ok]
    width = xy1[ok]
    u = np.c_[expected, scan]
    # Do not let a nearly horizontal lip on a slightly different row
    # masquerade as an enormous error in depth.
    lookup = cKDTree(u)
    distance, indices = lookup.query(np.c_[width, scan])
    reach = (expected[indices] - width) * pitch
    slope = np.abs(np.gradient(gaussian_filter1d(expected, 0.55 / pitch)))
    cut = (
        (abs(xyz[:, 0] - rest[294, 0]) < 27.0)
        & (slope[indices] < 1.9)
        & (distance * pitch < 16.0)
    )
    # One sample per physical interval so native image resolution does not
    # influence the relative weight of that camera.
    cut &= np.arange(len(expected)) % max(1, round(sampling / pitch)) == 0
    weight = gain / (1.0 + 0.55 * slope[indices][cut] ** 2)
    J = sign * pitch * lens.differential(xyz[cut])[:, 0]
    return (xyz[cut], J, reach[cut], weight)
