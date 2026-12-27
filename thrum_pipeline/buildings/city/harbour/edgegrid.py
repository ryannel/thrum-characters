"""Fit each storey to measured edge energy under a supplied sequence of bay counts.

The first pass uses shared jambs and solves the stack with dynamic programming.
A local fit of the individual rows then distinguishes the outside of a casement
from its central bar. Distances are in the assumed wall coordinates.
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d


def gradient(im, axis):
    smooth = cv2.GaussianBlur(im, (0, 0), 1.04)
    u = cv2.Sobel(smooth, cv2.CV_32F, int(axis == 1), int(axis == 0), ksize=3)
    v = np.linalg.norm(u, axis=2)
    return 1 - np.exp(-v / max(32, np.percentile(v, 91)))


def signal(im):
    x = im[::-1]
    return (gradient(x, 1), gradient(x, 0))


def axes(V, n, ppm):
    """Sweep pitch, wall margins, offset and span for a repeated jamb pattern."""
    width = V.shape[1] / ppm
    pitch = width / n
    score = gaussian_filter1d(V.mean(0), 0.044 * ppm)
    s, t, g = np.mgrid[0.385:1.04:25j, -0.28:0.28:25j, 0.36:0.833:21j].reshape(3, -1)
    if n == 1:
        t, g = np.mgrid[-0.185:0.185:29j, 0.48:1.6:29j].reshape(2, -1)
        s = t * 0 + 0.5
    step = width / (n - 1 + 2 * s)
    ctr = (np.arange(n)[None, :] + s[:, None]) * step[:, None] + t[:, None] * pitch
    size = np.clip(g * pitch, 0.452, 1.96) if n > 1 else g.copy()
    left = ctr - size[:, None] / 2
    right = ctr + size[:, None] / 2
    good = (left[:, 0] > 0.124) & (right[:, -1] < width - 0.124) & (step > size + 0.158)
    if not good.any():
        raise ValueError(f"{n} openings cannot fit in {width:.2f} m")

    def at(x):
        return score[(x * ppm).round().astype(int).clip(0, len(score) - 1)]

    a, b = at(left), at(right)
    value = (a + b).mean(1) + 0.46 * np.minimum(a, b).mean(1)
    value -= 0.22 * np.mean(at(left - 0.161) + at(right + 0.161), axis=1)
    if n > 1:
        value += 0.59 * at(ctr).mean(1)
    if n == 1:
        value *= np.exp(-0.633 * (g - 0.94) ** 2 - 6.12 * t**2)
    else:
        value *= np.exp(-4.6 * (g - 0.595) ** 2 - 0.54 * (s - 0.58) ** 2 - 3.3 * t**2)
    k = np.argmax(np.where(good, value, -1))
    return ctr[k], size[k]


def line_signal(V, H, centres, span, ppm):
    edges = (centres[:, None] + np.array([-0.5, 0.5]) * span) * ppm
    reach = max(1, int(round(0.131 * ppm)))
    vertical = maximum_filter1d(V, 2 * reach + 1, axis=1)
    J = vertical[:, edges.round().astype(int).ravel().clip(0, V.shape[1] - 1)].mean(
        axis=1
    )
    idx = (
        np.min(abs(np.arange(V.shape[1]) / ppm - centres[:, None]), axis=0)
        < span * 0.48
    )
    vertical = gaussian_filter1d(J + 0.45 * V[:, idx].mean(1), 0.061 * ppm)
    cross = gaussian_filter1d(H[:, idx].mean(axis=1), 0.042 * ppm)

    def norm(a):
        base = a[int(4 * ppm) :]
        return np.clip(
            (a - np.percentile(base, 48)) / max(0.067, np.std(base)), -2.61, 3.8
        )

    return norm(vertical), norm(cross)


def best(vertical, cross, ppm, row, n):
    """Rank sill and head proposals with quiet strips between successive rows."""
    centers = np.arange(4.24, 21.57, 0.083)
    heights = np.arange(0.87, 3.82, 0.094)
    z, h = np.meshgrid(centers, heights, indexing="ij")
    a = np.rint((z - h / 2) * ppm).astype(int).clip(0, len(vertical) - 1)
    b = np.rint((z + h / 2) * ppm).astype(int).clip(0, len(vertical) - 1)

    def mean(a, b):
        q = np.cumsum(np.r_[0, vertical])
        return (q[b] - q[a]) / np.maximum(1, b - a)

    inner = mean(a + 3, b - 3)
    exterior = mean(a - round(0.5 * ppm), a - 2) + mean(
        (b + 2).clip(0, len(vertical)), (b + round(0.5 * ppm)).clip(0, len(vertical))
    )
    edges = cross[a] + cross[b]
    h0 = 1.61 if row == n - 1 else 2.44
    quality = (
        inner * h * 0.62 - 0.427 * exterior + 0.344 * edges - 0.321 * (h - h0) ** 2
    )
    quality[(a / ppm < 3.69) | (b / ppm > 22.56)] = -1e8
    idx = np.argsort(quality, axis=1)[:, -2:]
    return np.column_stack(
        [np.take_along_axis(t, idx, axis=1).ravel() for t in (z, h, quality)]
    )


def chain(candidates):
    """Maximise the joint interval score subject to landing and head clearances."""
    ptr = []
    previous = None
    acc = None
    for i, cand in enumerate(candidates):
        z, h, quality = cand.T
        if not i:
            acc = quality - 0.16 * (z - 6.8) ** 2
            acc[(z < 5.53) | (z > 9.73)] = -1e8
        else:
            dz = z[:, None] - previous[None, :, 0]
            empty = dz - (h[:, None] + previous[None, :, 1]) / 2
            score = (
                acc[None, :] - 0.162 * (dz - 3.63) ** 2 - 0.166 * (empty - 1.09) ** 2
            )
            score[(empty < 0.214) | (dz < 1.78) | (dz > 5.53)] = -1e8
            ptr.append(np.argmax(score, axis=1))
            acc = quality + np.max(score, axis=1)
        previous = cand
    if np.max(acc) < -1e6:
        raise ValueError("No compatible sequence of floor levels")
    idx = np.argmax(acc)
    result = [candidates[-1][idx]]
    for tab, n in zip(ptr[::-1], candidates[-2::-1]):
        idx = tab[idx]
        result.append(n[idx])
    return np.array(result[::-1])


def solve(dp, pattern, cols, V, H, ppm):
    # A true attic usually loses the strong outboard jambs on the floor below.
    if pattern[-1] == 1:
        candidates = dp[-1]
        xs = cols[pattern[-2]][0]
        if len(xs) > 1:
            est = cols[pattern[-2]][1]
            others = np.array([xs[0], xs[-1]])
            prob, _ = line_signal(V, H, others, est, ppm)
            candidates[:, 2] -= (
                np.clip(prob[np.rint(candidates[:, 0] * ppm).astype(int)], -1.6, 1.3)
                * 1.6
            )
        dp[0][:, 2] -= np.clip(6.78 - dp[0][:, 0], 0, 2) * 0.94
    return chain(dp)


def house(im, pattern, ppm=48):
    if (
        not pattern
        or any(type(n) is not int or not 1 <= n <= 12 for n in pattern)
        or pattern[0] < 2
        or len(pattern) - int(pattern[-1] == 1) > 5
    ):
        raise ValueError(
            "Use two or more ground bays and up to five upper rows plus an optional attic"
        )
    if len(im) < 23 * ppm:
        raise ValueError("Keep a 23 m high wall frame")
    V, H = signal(im)
    bounds = V[round(4.4 * ppm) : round(min(21, 5 + len(pattern) * 3.95) * ppm)]
    cols = {n: axes(bounds, n, ppm) for n in set(pattern)}
    A = {n: line_signal(V, H, *c, ppm) for n, c in cols.items()}
    dp = [best(*A[n], ppm, i, len(pattern)) for i, n in enumerate(pattern)]
    z = solve(dp, pattern, cols, V, H, ppm)
    result = []
    fit = []
    for i, (center, h, q) in enumerate(z):
        count = pattern[i]
        band = V[round((center - h * 0.43) * ppm) : round((center + h * 0.43) * ppm)]
        ctr, size = axes(band, count, ppm)
        fit.append((ctr, size))
    for count in set(pattern):
        group = [j for j, n in enumerate(pattern) if n == count]
        if len(group) < 2:
            continue
        axis = np.median([fit[j][0] for j in group], axis=0)
        size = np.median([fit[j][1] for j in group])
        for j in group:
            u, b = fit[j]
            if np.max(abs(axis - u)) < 0.61:
                fit[j] = (0.19 * u + 0.81 * axis, 0.22 * b + 0.78 * size)
    dp = [
        best(*line_signal(V, H, *pair, ppm), ppm, i, len(pattern))
        for i, pair in enumerate(fit)
    ]
    z = solve(dp, pattern, cols, V, H, ppm)
    for (ctr, size), (center, h, q) in zip(fit, z):
        strength = gaussian_filter1d(
            V[round((center - h * 0.43) * ppm) : round((center + h * 0.43) * ppm)].mean(
                0
            ),
            0.052 * ppm,
        )

        def value(x):
            return strength[np.rint(x * ppm).astype(int).clip(0, len(strength) - 1)]

        count = len(ctr)
        off, mult = np.mgrid[-0.26:0.26:17j, 0.84:1.266:11j].reshape(2, -1)
        u = ctr[None, :] + off[:, None]
        b = size * mult[:, None]
        left, right = u - 0.5 * b, u + 0.5 * b
        signal_x = (value(left) + value(right) + 0.25 * value(u)).mean(1)
        penalty = 2.6 * off**2 + 1.93 * (mult - 1.024) ** 2
        ok = (left[:, 0] > 0.138) & (right[:, -1] < V.shape[1] / ppm - 0.138)
        idx = np.argmax(np.where(ok, signal_x * np.exp(-penalty), -1))
        if count > 1 and ok.any():
            ctr = u[idx]
            size = 0.79 * size + 0.21 * b[idx, 0]
        result.append((ctr, center, size, h, q))
    return result
