"""Motion estimates from independent image pairs, in a fixed registration.

The checks reject patch drift, disappearing marks, untextured areas and
nearby conflicting tracks. No mesh displacement enters the estimator.
"""

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
import cv2


@dataclass(frozen=True)
class Tracks:
    xy: np.ndarray
    delta: np.ndarray
    confidence: np.ndarray
    cycle: np.ndarray
    correlation: np.ndarray
    disagreement: np.ndarray


def _contrast(im):
    x = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype("f")
    short = cv2.GaussianBlur(x, (0, 0), 0.7)
    high = short - cv2.GaussianBlur(short, (0, 0), 6.0)
    return np.clip(0.46 * short + 3.8 * high + 63.0, 0, 255).astype("u1")


def _patch(a, xy, r):
    offsets = np.linspace(-r, r, 13, dtype="f")
    grid = np.stack(np.meshgrid(offsets, offsets), 2).reshape(1, -1, 2)
    px = cv2.remap(a, (xy[:, None] + grid).astype("f"), None, cv2.INTER_LINEAR).astype(
        float
    )
    px -= px.mean(1, keepdims=True)
    contrast = np.std(px, axis=1)
    return px / np.maximum(1.0, contrast[:, None]), contrast


def texture_motion(rgb, live, pitch, mask=None):
    if (
        rgb.shape != live.shape
        or rgb.dtype != np.uint8
        or live.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or not 0.07 <= pitch <= 0.85
    ):
        raise ValueError("Check images and millimetre pitch")
    g, h = (_contrast(a) for a in (rgb, live))
    pts = cv2.goodFeaturesToTrack(
        g, 3200, 0.00013, max(4, 2.4 / pitch), mask=mask, blockSize=9
    )
    if pts is None:
        raise ValueError("No visible texture")
    p = pts.reshape(-1, 2)
    r = max(6, int(round(2.5 / pitch)))
    size = r * 2 + 1
    args = dict(
        winSize=(size, size),
        maxLevel=4,
        minEigThreshold=2e-5,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 48, 0.003),
    )
    q, valid, err = cv2.calcOpticalFlowPyrLK(g, h, p, None, **args)
    back, ok, _ = cv2.calcOpticalFlowPyrLK(h, g, q, None, **args)
    cy = np.linalg.norm(back - p, axis=1) * pitch

    def inside(t):
        return ((t > r + 2) & (t < np.array(g.shape[::-1]) - r - 3)).all(1)

    good = (valid.ravel() > 0) & (ok.ravel() > 0) & inside(p) & inside(q) & (cy < 0.9)
    p, q, cy = p[good], q[good], cy[good]
    if len(p) < 12:
        raise ValueError("Insufficient reversible tracks")
    a, ca = _patch(g, p, r)
    b, cb = _patch(h, q, r)
    corr = (a * b).mean(1)
    delta = (q - p) * pitch
    dist, ids = cKDTree(p * pitch).query(p * pitch, k=8)
    dev = np.linalg.norm(delta[ids[:, 1:]] - delta[:, None], axis=-1)
    dif = np.median(dev / (1.0 + 0.13 * dist[:, 1:]), axis=1)
    confidence = np.exp(-0.5 * ((cy / 0.39) ** 2 + (dif / 1.3) ** 2))
    confidence *= np.clip((corr - 0.28) / 0.51, 0, 1) * np.clip(
        (np.minimum(ca, cb) - 2.5) / 6.0, 0, 1
    )
    return Tracks(p, delta, confidence, cy, corr, dif)


def material(camera, plane, tri, first, last, pos, tracks):
    """Compare reversible tracks to the same material points on the sculpt.

    Use perspective-correct barycentric weights. Reject the far surface
    when a fold, the cheek or the lip rim comes into view.
    """
    y, x = tracks.xy[:, ::-1].round().astype(int).T
    h, w = first.hit.shape
    if np.any((x < 0) | (x >= w) | (y < 0) | (y >= h)):
        raise ValueError("Invalid trace")
    faces = tri[first.hit[y, x]]
    uv = first.bary[y, x]
    b = np.c_[1.0 - uv.sum(1), uv]
    q0, q1 = pos
    z = camera.project(q0)[:, 2]
    inv = b / (1.0 - z[faces] * camera.inverse)
    bary = inv / inv.sum(1, keepdims=True)
    target = np.sum(q1[faces] * bary[:, :, None], axis=1)
    screen = camera.project(target)
    xy = plane.uv(screen[:, :2])
    delta = (xy - np.stack([x, y], 1)) * plane.step
    ij = np.rint(xy).astype(int)
    i, j = ij[:, 0].clip(0, w - 1), ij[:, 1].clip(0, h - 1)
    near = np.abs(last.depth[j, i] - screen[:, 2]) < max(1.6, 3.8 * plane.step)
    seen = (
        (first.part[y, x] == 1)
        & (last.part[j, i] == 1)
        & near
        & (i == ij[:, 0])
        & (j == ij[:, 1])
        & (first.normal[y, x, 2] > 0.37)
        & (last.normal[j, i, 2] > 0.32)
    )
    return delta, seen


def track_report(regions, tr, delta, seen, step, threshold=0.34):
    from inspection.score import rounded

    y, x = tr.xy[:, ::-1].round().astype(int).T
    result = {}
    for k, area in regions.areas():
        raw = area[y, x]
        reversible = raw & (tr.confidence >= threshold)
        use = reversible & seen
        count = int(use.sum())
        row = dict(
            detected=int(raw.sum()), retained=int(reversible.sum()), visible=count
        )
        result[k] = row
        if count < 6 or count < 0.16 * raw.sum():
            row["status"] = "insufficient"
            continue
        a, b = tr.delta[use], delta[use]
        err = np.linalg.norm(a - b, axis=1)
        u, v = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        # Compare trajectories in mm, not the norm of the mean trajectory.
        dot = np.sum(a * b)
        gain = dot / max(1.0e-6, np.sum(a * a))
        cosine = dot / max(1.0e-6, np.linalg.norm(a) * np.linalg.norm(b))
        state = "inspect"
        if np.median(u) < 0.92 and np.median(v) < 1.2:
            # A quiet patch can have excellent reversible tracks. Regaining
            # that stationary behaviour after excess motion is not data loss.
            state = (
                "quiet"
                if (
                    np.median(err) < 1.0
                    and np.percentile(err, 75) < 1.45
                    and np.median(tr.cycle[use]) < 0.3
                )
                else "inspect"
            )
        elif np.median(err) < 1.0:
            state = "close"
        elif gain < -0.1:
            state = "opposed"
        elif np.median(v) < 0.62 * np.median(u):
            state = "weak_motion"
        elif np.median(u) < 0.62 * np.median(v):
            state = "excess"
        elif cosine < 0.48:
            state = "misdirected"
        row.update(
            observed=rounded(np.median(u)),
            mesh=rounded(np.median(v)),
            status=state,
            observed_xy=list(map(rounded, np.median(a, axis=0))),
            mesh_xy=list(map(rounded, np.median(b, axis=0))),
            cosine=rounded(cosine),
            gain=rounded(gain),
            median_error=rounded(np.median(err)),
            p90_error=rounded(np.percentile(err, 90)),
            cycle=rounded(np.median(tr.cycle[use])),
        )
    return result
