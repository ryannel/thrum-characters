"""Visible body width across homologous planes in a moving strip.

A missing boundary, truncation or a different body part covering the ray
prevents a measurement. These are projected lengths, never circumferences.
"""

import cv2
import numpy as np
from inspection.charts import grid
from inspection.score import rounded
from dataclasses import replace


def cuts(mask, chart, allowed=None):
    """First exit on each side, with a second check outside and inside."""
    if (
        mask.dtype != bool
        or mask.ndim != 2
        or (
            allowed is not None
            and (allowed.dtype != bool or mask.shape != allowed.shape)
        )
    ):
        raise ValueError("Check outline support")
    uv = chart.pixels.astype("f")
    if (
        uv.shape[1] % 2 != 1
        or uv.shape[1] < 9
        or len(uv.shape) != 3
        or uv.shape[2] != 2
    ):
        raise ValueError("Need a centred sweep")
    inside = (
        cv2.remap(
            mask.astype("f"),
            uv,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=1.0,
        )
        > 0.5
    )
    permitted = (
        inside
        if allowed is None
        else cv2.remap(allowed.astype("B"), uv, None, cv2.INTER_NEAREST) > 0
    )
    m = inside.shape[1] // 2
    sides = []
    for step in (1, -1):
        ray = inside[:, m::step]
        good = permitted[:, m::step]
        n = (~ray).argmax(axis=1)
        ix = np.arange(m + 1)
        # Exclude another segment merged into the contour and a transient
        # background gap. Allow one perimeter sample of label ambiguity.
        crossed = (ix[None, :] < n[:, None] - 1) & ~good
        outside = (ix[None, :] >= n[:, None]) & (ix[None, :] < n[:, None] + 3)
        ok = (
            (n >= 4)
            & (n <= m - 2)
            & ~(outside & ray).any(1)
            & (crossed.sum(1) <= 1)
            & good[:, 0]
        )
        sides.append(np.where(ok, (n - 0.5) * chart.step[0], np.nan))
    return np.stack(sides, axis=1)


def trace(strip, height, xy, scale, mask, allowed=None):
    # Three samples outside support prevent the edge of the chart counting.
    g = grid(
        replace(strip, radius=strip.radius * 1.95), xy, scale, height, resolution=2.0
    )
    return cuts(mask, g, allowed)


def profiles(direct, second, mesh):
    """Paired absolute and differential widths with a detector sensitivity test."""
    a, b, c = [np.asarray(q, float) for q in (direct, second, mesh)]
    if not (
        a.ndim == 3
        and a.shape[2] == 2
        and a.shape[0] == 2
        and a.shape == b.shape == c.shape
    ):
        raise ValueError("Need two states and two boundaries")
    use = np.isfinite([a, b, c]).all(axis=(0, 1, 3))
    coverage = rounded(use.mean())
    count = int(use.sum())
    if count < 12 or coverage < 0.19:
        return dict(coverage=coverage, status="insufficient", stations=count)
    a, b, c = [v[:, use].sum(2) for v in (a, b, c)]

    def stats(x, y, z):
        variation = np.abs(x - y)
        err = z - x
        residual = np.abs(err)
        noise = float(np.median(variation))
        spread = float(np.median(residual))
        state = "inspect"
        if noise > 11.0 or np.percentile(variation, 80) > 23.0:
            state = "weak"
        elif spread > max(11.0, 1.4 * noise):
            state = "failed"
        elif spread < 4.0 and np.percentile(residual, 90) < 9.0:
            state = "close"
        return dict(
            observed=rounded(np.median(x)),
            mesh=rounded(np.median(z)),
            error=rounded(spread),
            p90=rounded(np.percentile(residual, 90)),
            signed=rounded(np.median(err)),
            detector=rounded(noise),
            status=state,
        )

    return dict(
        coverage=coverage,
        status="measured",
        stations=count,
        width_rest=stats(a[0], b[0], c[0]),
        width_active=stats(a[1], b[1], c[1]),
        width_change=stats(a[1] - a[0], b[1] - b[0], c[1] - c[0]),
    )


def record(book, case, zone, summary):
    for k in ("width_rest", "width_active", "width_change"):
        s = summary.get(k, {})
        state = s.get("status", summary["status"])
        book.add(
            case,
            zone,
            k,
            state,
            "mm",
            coverage=summary["coverage"],
            tolerance=2.5,
            error=None if state in ("rejected", "insufficient", "weak") else s["error"],
            details=dict(**s, stations=summary.get("stations", 0)),
        )
