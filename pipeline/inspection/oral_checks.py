"""Source consistency and profile travel in a registered mouth crop.

The colour check is a veto for a possible missed label. A positive result
is never a replacement label. A negative result carries no evidence of
absence. It needs a mouth ROI, but never sees the enamel classifier, the
other expression, the rig, or a render.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from harness.silhouette_motion import studio_edge, contour


def indicator(image, step, hole):
    if (
        image.ndim != 3
        or image.shape[-1] != 3
        or image.dtype != np.uint8
        or hole.dtype != bool
        or hole.shape != image.shape[:2]
        or not 0.02 <= step <= 0.55
    ):
        raise ValueError("Check RGB image, mouth support and physical pitch")

    # Require a warm, relatively achromatic patch adjoining the dark interior.
    def kernel(radius):
        w = max(1, int(round(radius / step)))
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w * 2 + 1, w * 2 + 1))

    pic = cv2.GaussianBlur(image.astype("f"), (0, 0), 0.14 / step)
    r, g, b = pic.transpose(2, 0, 1)
    patch = hole
    # Conservative for the current ungraded, daylight studio captures.
    chroma = g - 0.76 * r
    light = (g > 76.0) & (chroma > 1.0) & ((g - b) > 4.0) & ((r - b) > 5.0)
    win = cv2.dilate(patch.astype("B"), kernel(0.88)) > 0
    shade = (chroma < -11.0) & (g < 118.0) & patch
    near = cv2.dilate(shade.astype("B"), kernel(4.5)) > 0
    margin = light & win & near
    margin = cv2.morphologyEx(margin.astype("B"), cv2.MORPH_OPEN, kernel(0.38))
    n, ids, boxes, _ = cv2.connectedComponentsWithStats(margin)
    ref = np.zeros_like(hole)
    for i, (x, y, w, h, size) in enumerate(boxes[1:], 1):
        if size * step**2 < 2.8 or min(w, h) * step < 1.0:
            continue
        where = ids == i
        if (patch & where).sum() < size * 0.63:
            continue
        if np.percentile(chroma[where], 77) < 10:
            continue
        ref[where] = 1
    return ref


@dataclass(frozen=True)
class Conflict:
    evidence: np.ndarray
    missed: np.ndarray
    status: str
    stats: dict


def challenge(image, step, opening, enamel):
    if enamel.shape != opening.shape or enamel.dtype != bool:
        raise ValueError("Check tooth classification")
    evidence = indicator(image, step, opening)
    # A border shift between the two sensors does not mean a missing tooth.
    if enamel.any():
        outside = (
            cv2.distanceTransform(
                (~enamel).astype("B"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
            * step
            > 0.65
        )
        missed = evidence & outside
    else:
        missed = evidence.copy()
    area = lambda m: round(float(m.sum() * step**2), 4)
    seen = area(evidence)
    lost = area(missed)
    state = (
        "insufficient"
        if seen < 4
        else "failed" if lost > max(4.0, 0.23 * seen) else "inspect"
    )
    return Conflict(
        evidence,
        missed,
        state,
        dict(detected_mm2=seen, missed_mm2=lost, labelled_mm2=area(enamel)),
    )


def log_source(book, case, item):
    valid = item.status != "insufficient"
    book.add(
        case,
        "enamel",
        "source_conflict",
        item.status,
        "mm²",
        error=item.stats["missed_mm2"] if valid else None,
        tolerance=4.0,
        coverage=float(valid),
        details=item.stats,
    )


def profile_traces(neutral, posed, rest, action, sign):
    """Photographed and rendered silhouette in pixels, positive forward.

    All four arrays stay in one lens. Never compensate for a shifted jaw by
    locally registering on the chin. Exclude clipped skin and flat fields.
    """
    if (
        sign not in (-1, 1)
        or neutral.shape != posed.shape
        or neutral.ndim != 3
        or neutral.shape[-1] != 3
        or rest.shape != action.shape
        or rest.shape != neutral.shape[:2]
        or rest.dtype != bool
        or action.dtype != bool
    ):
        raise ValueError("Check corresponding profile crops")
    h, w = rest.shape
    traces = []
    for im in (neutral, posed):
        edge = studio_edge(im[:, ::sign].copy(), (0, 0, w, h))
        edge[edge > w - 31] = np.nan
        traces.append(edge)
    for mask in (rest, action):
        traces.append(contour(mask[:, ::sign].astype("f") - 0.5))
    return np.array(traces)


def compare_rows(traces, step):
    if (
        traces.ndim != 2
        or len(traces) != 4
        or not traces.shape[1]
        or not 0.02 <= step <= 0.55
    ):
        raise ValueError("Check side traces")
    valid = np.isfinite(traces).all(axis=0)
    coverage = float(valid.mean())
    if coverage < 0.82:
        return coverage, {}
    a, b, c, d = traces[:, valid] * step
    observed = b - a
    mesh = d - c

    def stats(x, y):
        e = y - x
        rms = lambda v: round(float(np.mean(v**2) ** 0.5), 4)
        return dict(
            rms=rms(e),
            bias=round(float(e.mean()), 4),
            p95=round(float(np.percentile(abs(e), 95)), 4),
            observed_rms=rms(x),
            mesh_rms=rms(y),
        )

    # Never present the mean pixel coordinate of a silhouette as motion.
    return coverage, dict(
        rest_offset=stats(a, c),
        posed_offset=stats(b, d),
        excursion=stats(observed, mesh),
    )


def log_profile(book, case, traces, center, step, residual):
    """Three fixed vertical intervals with respect to neutral mouth centre.

    They sample the silhouette, potentially including teeth. They are not
    tissue labels, and moving lips can cross more than one interval.
    """
    y = (np.arange(traces.shape[1]) - center) * step
    for name, lo, hi in [("upper", -13, 2), ("middle", 2, 17), ("lower", 17, 32)]:
        coverage, rows = compare_rows(traces[:, (y >= lo) & (y < hi)], step)
        for k in ("rest_offset", "posed_offset", "excursion"):
            details = rows.get(k, {})
            if k != "excursion" and rows:
                details = {t: details[t] for t in ("rms", "bias", "p95")}
            value = details.get("rms")
            tol = max(1.25, 2.0 * residual)
            status = "weak" if value is None else "failed" if value > tol else "inspect"
            book.add(
                case,
                "outline." + name,
                k,
                status,
                "mm",
                error=value,
                coverage=coverage,
                tolerance=0.25,
                details=dict(**details, alert_mm=tol),
            )
