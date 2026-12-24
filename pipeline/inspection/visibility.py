"""Visible material tests in calibrated image planes, without per-part alignment."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class Evidence:
    likely: np.ndarray
    core: np.ndarray
    possible: np.ndarray
    split_dice: float


def dice(a, b):
    if a.shape != b.shape:
        raise ValueError("Check common plane")
    count = int(a.sum()) + int(b.sum())
    return float(2 * (a & b).sum() / count) if count else 1.0


def infer(prob, ids, shape, mask=None):
    """Nested bounds from two readings of the *same* photograph.

    Probabilities are scores. Neither the band nor the mirror test gives
    frequentist coverage. Keep the candidate entirely out of this decision.
    """
    if prob.ndim != 4 or prob.shape[0] != 2 or not ids or not np.isfinite(prob).all():
        raise ValueError("Supply both readings")
    if min(ids) < 0 or max(ids) >= prob.shape[-1] or len(set(ids)) != len(ids):
        raise ValueError("Check label set")
    if (
        prob.min() < -1e-4
        or prob.max() > 1.0001
        or np.max(np.abs(prob.sum(-1) - 1)) > 0.005
    ):
        raise ValueError("Unnormalised scores")
    a, b = [
        cv2.resize(x, shape[:2][::-1], interpolation=cv2.INTER_LINEAR)
        for x in prob[..., list(ids)].sum(-1)
    ]
    if mask is not None:
        a = a * mask
        b = b * mask
    top = np.maximum(a, b)
    bottom = np.minimum(a, b)
    return Evidence(
        (a + b) * 0.5 >= 0.5, bottom >= 0.68, top >= 0.28, dice(a >= 0.5, b >= 0.5)
    )


def coordinates(mask, scale):
    y, x = np.where(mask)
    xx = np.percentile(x, [2, 98])
    yy = np.percentile(y, [2, 98])
    return (
        np.array([x.mean(), y.mean()]) * scale,
        np.array([np.diff(xx)[0] + 1, np.diff(yy)[0] + 1]) * scale,
    )


def distance(a, b, scale):
    """Distances in both directions. Retain tails when a corner is missing."""
    kernel = np.ones((3, 3), np.uint8)

    def edge(v):
        return v & (cv2.erode(v.astype("B"), kernel) == 0)

    def outward(x, y):
        return (
            cv2.distanceTransform((~y).astype("B"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
                x
            ]
            * scale
        )

    x, y = edge(a), edge(b)
    if not x.any() or not y.any():
        return None
    d1, d2 = outward(x, y), outward(y, x)
    return float(np.mean([d1.mean(), d2.mean()])), float(
        max(np.percentile(d, 95) for d in (d1, d2))
    )


def rounded(x):
    return round(float(x), 4)


def measure(estimate, candidate, step, uncertainty=0.4, visible=1.0, threshold=4.0):
    """Area, position, span, ordinary and strict overlap and contour error.

    step is model mm / pixel. Positive dy means the mesh sits below the
    observation. A missing target or a missing candidate is still a recorded
    error. Absent evidence on both sides is not a successful fit.
    """
    a, b = estimate.likely, np.asarray(candidate)
    if (
        b.dtype != bool
        or a.shape != b.shape
        or a.dtype != bool
        or a.ndim != 2
        or not 0.001 <= step <= 10
        or uncertainty < 0
        or not 0 <= visible <= 1
    ):
        raise ValueError("Check visible material and scale")
    if np.any(estimate.core & ~a) or np.any(a & ~estimate.possible):
        raise ValueError("Invalid nested evidence")
    raw = [v.sum() * step**2 for v in (a, b, estimate.core, estimate.possible)]
    aa, bb, inner, outer = raw
    info = dict(
        observed=rounded(aa),
        mesh=rounded(bb),
        low=rounded(inner),
        high=rounded(outer),
        split_dice=rounded(estimate.split_dice),
        area_delta=rounded(bb - aa),
    )
    if max(aa, bb, outer) < threshold:
        return dict(status="insufficient", details=info, coverage=0.0, error=None)
    reliability = estimate.split_dice
    coverage = visible * reliability
    if outer >= threshold and aa < threshold and bb < threshold:
        return dict(status="weak", details=info, coverage=rounded(coverage), error=None)
    uncertain = (
        visible < 0.5
        or reliability < 0.64
        or (outer > threshold and inner < 0.30 * outer)
    )
    info["uncertain"] = bool(uncertain)
    if aa >= threshold:
        info["ratio"] = rounded(bb / aa)
    if aa >= threshold and bb >= threshold:
        ca, sa = coordinates(a, step)
        cb, sb = coordinates(b, step)
        for key, x in zip(
            ("dx", "dy", "width_delta", "height_delta"), np.r_[cb - ca, sb - sa]
        ):
            info[key] = rounded(x)
        distances = distance(a, b, step)
        if distances:
            info["mean_edge_mm"], info["p95_edge_mm"] = map(rounded, distances)
    # Strict overlap uses only strong positives and strong negatives. Report
    # a separate displaced-pixel count after allowing for registration error.
    rad = int(round(np.clip(uncertainty / step, 0, 96)))
    ker = np.ones((2 * rad + 1, 2 * rad + 1), np.uint8)

    def near(mask):
        return cv2.dilate(mask.astype("B"), ker) > 0

    miss = estimate.core & ~near(b)
    excess = b & ~near(estimate.possible)
    info.update(
        missing_mm2=rounded(miss.sum() * step**2),
        extra_mm2=rounded(excess.sum() * step**2),
        dice=rounded(dice(a, b)),
        margin_mm=rounded(step * rad),
    )
    state = "inspect"
    if uncertain:
        state = "weak"
    elif inner > threshold and bb < max(threshold, inner * 0.25):
        state = "missing"
    elif bb > max(threshold, outer * 1.7):
        state = "excess"
    elif inner >= threshold and bb < inner * 0.7:
        state = "deficit"
    elif info["dice"] < 0.60:
        state = "failed"
    elif (
        info["dice"] > 0.83
        and 0.85 <= info.get("ratio", 0.0) <= 1.15
        and info.get("p95_edge_mm", np.inf) < max(2.5, 2.0 * uncertainty)
    ):
        state = "close"
    return dict(
        status=state,
        details=info,
        error=rounded(1.0 - dice(a, b)),
        coverage=rounded(coverage),
    )


def add(book, case, zone, result):
    """Emit independent numeric scales so area cannot hide a shifted object."""
    d = result["details"]
    gap = result["status"] in ("weak", "insufficient")
    book.add(
        case,
        zone,
        "overlap",
        result["status"],
        "1−Dice",
        error=None if gap else result["error"],
        tolerance=0.035,
        coverage=result["coverage"],
        details={**d, "estimate_error": result["error"]},
    )
    for key, unit, tol in (
        ("area_delta", "mm²", 4.0),
        ("dx", "mm", 0.55),
        ("dy", "mm", 0.55),
        ("width_delta", "mm", 0.8),
        ("height_delta", "mm", 0.8),
        ("mean_edge_mm", "mm", 0.4),
        ("p95_edge_mm", "mm", 0.85),
    ):
        value = d.get(key)
        state = "weak" if gap else "insufficient" if value is None else "inspect"
        book.add(
            case,
            zone,
            key,
            state,
            unit,
            error=abs(value) if value is not None and not gap else None,
            tolerance=tol,
            coverage=result["coverage"] if value is not None else 0.0,
            details=dict(signed=value),
        )
