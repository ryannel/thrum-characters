"""Neutral-relative tests of motion seen in a fixed profile camera.

Image coordinates are pixels and pitch is mm/px. An outline is a row of
rightmost foreground intersections, not a landmark carried with the skin.
"""

import cv2
import numpy as np
from harness.stage import similarity


def bone_frame(rest, moving, bridge, tip, pitch):
    """Align the back of the head and scalp without looking at the mouth."""
    if rest.shape != moving.shape or pitch <= 0 or rest.ndim != 3:
        raise ValueError("Check profile observations")
    a, b = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (rest, moving)]
    y, x = np.ogrid[: a.shape[0], : a.shape[1]]
    behind = x < tip[0] - 68.0 / pitch
    stable = (y < bridge[1] - 28.0 / pitch) | (behind & (y < tip[1]))
    corners = cv2.goodFeaturesToTrack(
        a, 400, 0.001, max(5, 2.8 / pitch), mask=stable.astype("u1"), blockSize=9
    )
    if corners is None:
        raise ValueError("No skull texture")
    p = corners.reshape(-1, 2)
    opt = dict(winSize=(29, 29), maxLevel=3)
    q, ok, err = cv2.calcOpticalFlowPyrLK(a, b, p, None, **opt)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **opt)
    keep = (
        (ok.ravel() > 0)
        & (valid.ravel() > 0)
        & (err.ravel() < 24)
        & (np.linalg.norm(back - p, axis=1) * pitch < 0.5)
    )
    n = int(keep.sum())
    if n < 20:
        raise ValueError("Insufficient profile texture")
    mat, residual = similarity(q[keep], p[keep], np.ones(n), 0.5 / pitch)
    if (
        abs(np.linalg.det(mat[:, :2]) - 1) > 0.15
        or abs(mat[1, 0]) > 0.10
        or np.median(residual) * pitch > 1.0
    ):
        raise ValueError("Profile bearing changed")
    return mat, dict(
        flow=n,
        warp=mat.tolist(),
        residual_px=np.percentile(residual, [50, 90, 100]).tolist(),
    )


def contour(score, threshold=0.0):
    """Rightmost threshold crossing in a signed field, NaN where clipped."""
    if score.ndim != 2 or score.shape[1] < 2:
        raise ValueError("Need a field")
    inside = score > threshold
    i = np.arange(len(inside))
    x = inside.shape[1] - 1 - inside[:, ::-1].argmax(axis=1)
    valid = inside[i, x] & (x < inside.shape[1] - 1)
    x = x.clip(0, inside.shape[1] - 2)
    a, b = score[i, x].astype(float), score[i, x + 1].astype(float)
    return np.where(valid, x + (a - threshold) / np.maximum(a - b, 1.0e-9), np.nan)


def studio_edge(image, box):
    """Against a plain, light grey background sampled along the right margin."""
    x0, y0, x1, y1 = box
    band = image[y0:y1, x0:x1].astype("f")
    if band.shape != (y1 - y0, x1 - x0, 3) or band.shape[1] < 50:
        raise ValueError("Profile extends beyond field")
    ref = np.median(band[:, -30:], axis=1, keepdims=True)
    dist = np.linalg.norm(cv2.GaussianBlur(band - ref, (5, 5), 1.25), axis=-1)
    noise = np.percentile(dist[:, -30:], 99.0)
    if noise > 16:
        raise ValueError("Need a clean reference margin")
    return x0 + contour(dist, max(24.0, noise * 3.5))


def excursion(ref, target, base, candidate, pitch):
    """Change in viewed outline, excluding missing samples rather than filling."""
    if pitch <= 0 or not (ref.shape == target.shape == base.shape == candidate.shape):
        raise ValueError("Mismatched profile rows")
    observed = (target - ref) * pitch
    predicted = (candidate - base) * pitch
    valid = np.isfinite(observed) & np.isfinite(predicted)
    if not valid.size or valid.mean() < 0.96:
        raise ValueError("Insufficient common silhouette")
    error = predicted[valid] - observed[valid]

    def rms(e):
        return round(float(np.sqrt(np.mean(e**2))), 3)

    return dict(
        rows=int(valid.sum()),
        rms=rms(error),
        still=rms(observed[valid]),
        bias=round(float(error.mean()), 3),
        p90=round(float(np.percentile(abs(error), 90)), 3),
        measured_span=np.percentile(observed[valid], [5, 95]).round(3).tolist(),
        fitted_span=np.percentile(predicted[valid], [5, 95]).round(3).tolist(),
    )
