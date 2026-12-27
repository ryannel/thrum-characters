"""Fit a continuous terrace with level cornices and stacked openings.

The assumption is opt-in. Repeat the pitch within a house, never across its
party walls. Reject floors that would be forced into the common grid.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .edgegrid import best, line_signal, signal


def stacks(crop, levels, n, ppm):
    V, _ = signal(crop)
    width = V.shape[1] / ppm
    curves = []
    for z, h in levels:
        band = V[round((z + 0.145 * h) * ppm) : round((z + 0.855 * h) * ppm)]
        weight = gaussian_filter1d(band.mean(0), 0.056 * ppm)
        # Keep repeated vertical edges and downweight occasional foreground lines.
        curves.append(weight / max(0.08, np.percentile(weight, 88)))
    measure = np.median(curves, axis=0) * 0.63 + np.mean(curves, axis=0) * 0.37

    def at(x):
        return measure[(x * ppm).round().astype(int).clip(0, len(measure) - 1)]

    a, b, t = np.mgrid[0.695:1.04:23j, 0.3:0.716:29j, -0.28:0.28:32j].reshape(3, -1)
    span = width / n
    centres = width * 0.5 + span * (
        t[:, None] + (np.arange(n) - (n - 1) * 0.5) * a[:, None]
    )
    radius = 0.5 * span * b[:, None]
    left, right = centres - radius, centres + radius
    good = (
        (left[:, 0] > 0.147) & (right[:, -1] < width - 0.147) & ((a - b) * span > 0.16)
    )
    A, B = at(left), at(right)
    # A thin, very strong rail inside a divided sash can outscore a jamb.
    # Reward a centre bar inside BOTH side edges. Penalise narrow fractions
    # of the actual pitch, without penalising a broad full-width casement.
    quality = (
        np.minimum(A, B) * 0.68
        + 0.72 * (A + B)
        - 0.27 * (at(left - 0.185) + at(right + 0.185))
        - 0.08 * (at(left - 0.364) + at(right + 0.364))
        + 0.25 * at(centres)
    )
    score = (quality.mean(1) + 0.52 * quality.min(1)) * np.exp(
        -1.8 * (a - 0.901) ** 2
        - 0.885 * (b - 0.48) ** 2
        - 12 * np.maximum(0.474 - b / a, 0) ** 2
        - 2 * t**2
    )
    if not good.any():
        raise ValueError("Too many bays for a continuous frontage")
    idx = np.argmax(np.where(good, score, -1))
    return centres[idx], 2 * radius[idx, 0]


def contrast(crop, centres, width, vertical, horizontal, ppm):
    """Compare the window band with the local wall at the same elevation.

    A cornice or stone course also produces a strong horizontal edge. Subtract
    the response outside the casement before looking for lintels and sills.
    """
    x = np.arange(crop.shape[1]) / ppm
    dx = np.min(abs(x[:, None] - centres), axis=1)
    jamb = dx < 0.55 * width
    glass = dx < 0.42 * width
    flank = dx > 0.5 * width + min(0.19, 0.084 * width)
    if np.count_nonzero(flank) < 5 or not np.any(glass):
        return None
    wall = np.median(crop[::-1, flank], axis=1)
    colour = np.linalg.norm(crop[::-1, glass] - wall[:, None, :], axis=2)
    variation = np.mean(1.0 - np.exp(-colour / 73), axis=1)

    def norm(a):
        base = a[int(3.68 * ppm) : int(16 * ppm)]
        smooth = gaussian_filter1d(a, 0.038 * ppm)
        return ((smooth - np.percentile(base, 48)) / max(0.069, np.std(base))).clip(
            -2.2, 3.8
        )

    def response(field):
        return norm(field[:, jamb].mean(1) - field[:, flank].mean(1))

    inside = 0.5 * norm(variation) + 0.8 * response(vertical)
    return inside.cumsum(), maximum_filter1d(response(horizontal), 3)


def refine(signal, centre, height, ppm):
    """Refine both horizontal edges near a previously selected floor."""
    if signal is None:
        return centre, height
    sums, detail = signal

    def integral(y):
        return sums[np.rint(y * ppm).astype(int).clip(0, len(sums) - 1)]

    pair = []
    for side in (-1, 1):
        old = centre + height * side * 0.5
        pos = old + np.arange(-0.93, 0.94, 0.021)

        def mean(a, b):
            return (
                side
                * (integral(pos + side * b) - integral(pos + side * a))
                / ((b - a) * ppm)
            )

        contrast = mean(-0.444, -0.089) - mean(0.142, 0.446)
        steps = mean(-0.081, 0) - mean(0.101, 0.19)
        support = np.interp(pos * ppm, np.arange(len(detail)), detail)
        score = contrast + 0.42 * (steps + support) - 1.9 * (pos - old) ** 2
        k = np.argmax(score)
        pair.append(pos[k] if score[k] > 1.15 else old)
    low, high = pair
    if not 0.79 < high - low < 3.81 or low < 3.69 or high > 22.56:
        return centre, height
    return 0.5 * (high + low), high - low


def fit(crops, patterns, solutions, ppm):
    """Use robust floor priors, then refit the lintel and sill on each house."""
    if len(crops) < 2 or any(
        len(p) != len(patterns[0]) or len(set(p)) != 1 or len(p) < 2 for p in patterns
    ):
        raise ValueError(
            "Continuous terraces need at least two houses with matching storeys and vertically stacked bays"
        )
    intervals = np.array(
        [
            [
                [round(float(z - h * 0.5), 3), round(float(h), 3)]
                for _, z, _, h, _ in sol
            ]
            for sol in solutions
        ]
    )
    levels = np.median(intervals, axis=0)
    if np.max(abs((intervals - levels) @ np.array([1.0, 0.5]))) > 1.5:
        raise ValueError(
            "Storeys disagree. Fit stepped houses independently or adjust the projection."
        )
    for crop, previous in zip(crops, solutions, strict=True):
        centres, span = stacks(crop, levels, len(previous[0][0]), ppm)
        fields = signal(crop)
        vertical, cross = line_signal(*fields, centres, span, ppm)
        edges = contrast(crop, centres, span, *fields, ppm)
        fitted = []
        for i, ((bottom, height), prior) in enumerate(
            zip(levels, previous, strict=True)
        ):
            z, h, q = best(vertical, cross, ppm, i, len(levels)).T
            penalty = 3.0 * (z - bottom - height * 0.5) ** 2 + 1.66 * (h - height) ** 2
            idx = np.argmax(q - penalty)
            axis = centres
            if np.max(abs(prior[0] - centres)) < 0.25:
                axis = 0.44 * prior[0] + 0.56 * centres
            fitted.append((axis, z[idx], span, h[idx], q[idx]))
        refined = []
        for x, z, w, h, q in fitted:
            mid, size = refine(edges, z, h, ppm)
            refined.append((x, mid, w, size, q))
        # Never fit two overlapping storeys. Retain the joint solution instead.
        if any(
            a[1] + a[3] * 0.5 + 0.165 >= b[1] - b[3] * 0.5
            for a, b in zip(refined, refined[1:])
        ):
            yield fitted
        else:
            yield refined
