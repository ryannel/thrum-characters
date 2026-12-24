"""Motion of a visible facial profile, measured independently of tooth edges.

Inputs have anterior to the right, and vertical coordinates increase down.
All distances use the image pitch, never a recovered world distance. Detect
local extrema rather than chasing the upper row as it becomes visible.
"""

from itertools import product
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def points(edge, step, seed, *, smooth=0.64, tilt=0.45, reach=10.0, neutral=False):
    """Measure a lip crest and an anterior-inferior support point on the chin.

    A broad seed localises the tip of the nose. Chin and lower-lip sites
    are requested only at rest because the mandible moves. Missing,
    ambiguous or clipped sites cause abstention.
    """
    if (
        np.ndim(edge) != 1
        or not 0.03 <= step <= 0.32
        or not np.isfinite(seed)
        or not 0.3 <= smooth <= 1.5
        or not 0.1 <= tilt <= 0.9
        or not 6 <= reach <= 14
    ):
        raise ValueError("Check outline units or settings")
    y = np.arange(len(edge))
    valid = np.isfinite(edge)
    if not valid.any():
        return None
    h = gaussian_filter1d(step * np.interp(y, y[valid], edge[valid]), smooth / step)

    def xy(i):
        return [float(h[i]), float(i * step)]

    def select(mask, score):
        z = y[mask]
        if len(z) < 4 or not valid[z].all():
            return None
        i = z[np.argmax(score[z])]
        if i == 0 or i == len(y) - 1 or min(i - z.min(), z.max() - i) * step < 1.0:
            return None
        return i

    nose = select(abs(y - seed) * step <= reach, h)
    if nose is None:
        return None
    v = (y - nose) * step
    crests = find_peaks(h, prominence=0.30)[0]

    def peak(a, b):
        if v.max() < b + 1 or not valid[(v >= a - 1) & (v <= b + 1)].all():
            return None
        q = crests[(v[crests] > a) & (v[crests] < b)]
        return q[0] if len(q) == 1 else None

    upper = peak(13, 31)
    if upper is None:
        return None
    result = dict(
        nose=xy(nose),
        upper=xy(upper),
        span=float(h[nose] - h[upper]),
        drop=float(v[upper]),
    )
    if neutral:
        chin = select((v >= 53) & (v <= 86), h + tilt * v)
        lower = peak(34, 52)
        if chin is None or lower is None or not valid[nose : chin + 1].all():
            return None
        result.update(chin=xy(chin), lower=xy(lower))
    return result


def frame(rest):
    n, c = np.array(rest["nose"]), np.array(rest["chin"])
    length = np.linalg.norm(c - n)
    if not np.isfinite(length) or length < 20.0:
        raise ValueError("Check chord")
    down = (c - n) / length
    return n, np.array([[down[1], -down[0]], down])


def relative(rest, live):
    """Use one neutral chord for both frames, independent of the moving chin."""
    if not rest or not live:
        return None
    n, m = frame(rest)
    a = np.asarray(rest["upper"])
    b = np.asarray(live["upper"])
    lower = m @ (np.asarray(rest["lower"]) - n)
    delta = b - a
    dn = np.asarray(live["nose"]) - n
    before = m @ (a - n)
    after = m @ (b - n)
    return dict(
        neutral=float(before[0]),
        lower=float(lower[0]),
        active=float(after[0]),
        back=float(-delta[0]),
        rise=float(-delta[1]),
        to_chord=float(before[0] - after[0]),
        along_chord=float(before[1] - after[1]),
        nose_dx=float(dn[0]),
        nose_dy=float(dn[1]),
        neutral_span=rest["span"],
        active_span=live["span"],
    )


def measure(rest, action, step, seed):
    if np.shape(rest) != np.shape(action):
        raise ValueError("Mismatched outlines")
    trials = {}
    for smooth, tilt, reach in product(
        (0.48, 0.64, 0.84), (0.3, 0.45, 0.6), (8.0, 12.0)
    ):
        settings = dict(smooth=smooth, tilt=tilt, reach=reach)
        a = points(rest, step, seed, neutral=True, **settings)
        b = points(action, step, seed, **settings)
        trials[f"{smooth:g}_{tilt:g}_{reach:g}"] = relative(a, b)
    neutral = points(rest, step, seed, neutral=True)
    live = points(action, step, seed)
    main = relative(neutral, live)
    rows = [v for v in trials.values() if v]
    full = bool(main) and len(rows) == len(trials)
    bands = {}
    if full:
        for k in main:
            a = [v[k] for v in [main, *rows]]
            bands[k] = [min(a), max(a)]
    return dict(
        rest=neutral,
        pose=live,
        main=main,
        measured=len(rows),
        attempted=len(trials),
        complete=full,
        bands=bands,
        trials=trials,
    )


def contrast(ref, cur):
    """Candidate minus observed, including a conservative settings range."""
    if not ref["complete"] or not cur["complete"]:
        return None
    return {
        k: dict(
            error=v - ref["main"][k],
            low=cur["bands"][k][0] - ref["bands"][k][1],
            high=cur["bands"][k][1] - ref["bands"][k][0],
        )
        for k, v in cur["main"].items()
    }
