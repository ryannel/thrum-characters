"""An offline speech control experiment. Times in seconds, head coordinates in mm."""

import numpy as np
from base import ramp

# Jaw, round, spread, blade lift, lower lip tuck. The small inventory covers
# the English pilot. Unknown sounds must be mapped explicitly.
PHONE = [
    ("bmp", (0.00, 0.0, 0.0, 0.05, 0.0)),
    ("fv", (0.05, 0.0, 0.05, 0.06, 0.82)),
    ("tdn", (0.055, 0.0, 0.11, 0.96, 0.0)),
    ("l", (0.125, 0.0, 0.12, 1.0, 0.0)),
    ("sz", (0.045, 0.05, 0.24, 0.73, 0.0)),
    ("ʃʒ", (0.085, 0.76, 0.0, 0.66, 0.0)),
    ("kɡh", (0.16, 0.0, 0.08, 0.10, 0.0)),
    ("w", (0.04, 1.0, 0.0, 0.0, 0.0)),
    ("iɪj", (0.115, 0.0, 0.75, 0.1, 0.0)),
    ("uʊ", (0.093, 0.94, 0.0, 0.04, 0.0)),
    ("oOɔ", (0.175, 0.84, 0.0, 0.04, 0.0)),
    ("əɐʌ", (0.135, 0.03, 0.13, 0.06, 0.0)),
    ("Aɛ", (0.225, 0.0, 0.56, 0.04, 0.0)),
    ("æɑa", (0.28, 0.0, 0.37, 0.03, 0.0)),
]
TARGETS = {ch: np.asarray(p) for sequence, p in PHONE for ch in sequence}


def events(meta):
    dt = meta["frameSec"]
    cursor = meta["start"]
    seq = []
    if len(meta["tokens"]) != len(meta["frames"]):
        raise ValueError("Mismatched phoneme schedule")
    for sym, length in zip(meta["tokens"], meta["frames"]):
        a = cursor
        cursor += dt * length
        if sym in "$ .,!ˈˌ?":
            continue
        if sym not in TARGETS:
            raise ValueError("Unsupported phoneme " + sym)
        # Predicted token spans include silent tails. Limit the duration of a
        # gesture before relaxing. The lips anticipate the audible segment.
        stop = a + min(0.158, cursor - a)
        mid = (a + stop) * 0.5 - 0.070
        if sym in "bmp":
            mid = a + min(0.038, (stop - a) * 0.48) - 0.068
        seq.append((sym, mid, stop - a))
    if not seq:
        raise ValueError("No sounds")
    return seq


def controls(meta, times):
    t = np.asarray(times, dtype=float)
    ev = events(meta)
    # Different gestures overlap. Each channel has its own anticipation time.
    weight = np.zeros((len(t), 5))
    values = np.zeros_like(weight)
    pressure = np.zeros(len(t))
    for k, at, width in ev:
        lag = t[:, None] - at
        spread = np.array([0.048, 0.061, 0.060, 0.040, 0.048]) + width * 0.12
        influence = np.exp(-0.5 * (lag / spread) ** 2)
        if k in "tdln":
            influence[:, 3] *= 2.6
        if k in "wʃuOʊ":
            influence[:, 1] *= 2.8
        weight += influence
        values += influence * TARGETS[k]
        if k in "bmp":
            # Hold contact across two 60 Hz samples and through interpolation.
            press = ramp(at - 0.061, at - 0.021, t) * ramp(at + 0.065, at + 0.021, t)
            pressure = np.maximum(pressure, press)
    jaw, rounding, spread, lift, tuck = (values / np.maximum(weight, 0.78)).T
    free = 1 - pressure
    grin = 0.30 * ramp(ev[0][1] - 0.38, ev[-1][1] + 0.14, t) * ramp(6.91, 6.04, t)
    grin *= 1 - 0.85 * rounding * free
    return {
        "jawOpen": 1.16 * jaw * free,
        "mouthPucker": 0.86 * rounding * free,
        "mouthFunnel": 0.39 * rounding * free,
        "lipStretch": 0.43 * spread * free,
        "lowerTuck": tuck * free,
        "tongueTip": lift * free,
        "speechPress": pressure,
        "pressSmile": pressure * grin / 0.30,
        "mouthSmileLeft": grin,
        "mouthSmileRight": grin,
        "cheekSquintLeft": 0.42 * grin,
        "cheekSquintRight": 0.42 * grin,
        "sealBase": np.ones_like(t),
        "sealSmile": grin,
    }


def limit_margin(f, count):
    """Catmull-Clark limit stencils at the two half-step paths in the wet seam."""
    from base import catmull
    from lip_seal import margins
    from scipy import sparse

    m, quads = catmull(count, f)
    paths = margins(np.arange(count), f, False)
    rows = np.r_[*paths]
    local = np.full(m.shape[0], -1, int)
    local[rows] = np.arange(len(rows))
    # Endpoints shared by the lip arcs are not part of the constrained band.
    sel, corner = np.nonzero(local[quads] >= 0)
    v = quads[sel, corner]
    ii = local[v]
    n = np.bincount(ii, minlength=len(rows))[ii]
    matrix = (
        sparse.csr_matrix(
            (
                np.r_[1 / (n + 5), 4 / (n * (n + 5)), 1 / (n * (n + 5))],
                (
                    np.tile(ii, 3),
                    np.r_[
                        v, quads[sel, (corner + 1) % 4], quads[sel, (corner + 2) % 4]
                    ],
                ),
            ),
            shape=(len(rows), m.shape[0]),
        )
        @ m
    )
    idx = local[rows]
    result = matrix[idx]
    np.testing.assert_allclose(np.asarray(result.sum(1)).ravel(), 1.0, atol=1e-8)
    return result, len(paths[0])


def close_surface(v, f, limit):
    """Minimum differential offset bringing the wet margins into contact after subdivision."""
    from scipy import sparse
    from conform import neighbor

    m, nu = limit
    P = m @ v
    x = P[:, 0]
    hi = np.arange(nu)
    lo = np.arange(nu, len(x))
    a = max(x[hi].min(), x[lo].min())
    b = min(x[hi].max(), x[lo].max())
    r = abs(x - (a + b) / 2) / (0.5 * (b - a))
    q = np.flatnonzero(r < 0.984)

    def row(ix):
        ordered = ix[np.argsort(x[ix])]
        right = np.searchsorted(x[ordered], x[q]).clip(1, len(ix) - 1)
        l, h = ordered[right - 1], ordered[right]
        k = ((x[q] - x[l]) / np.maximum(0.00001, x[h] - x[l])).clip(0, 1)
        return sparse.csr_matrix(
            (np.r_[1 - k, k], (np.tile(np.arange(len(q)), 2), np.r_[l, h])),
            shape=(len(q), len(x)),
        )

    A = (row(hi) - row(lo)) @ m
    use = np.unique(A.indices)
    graph = neighbor(len(v), f)
    for _ in range(2):
        use = np.unique(np.r_[use, graph[use].indices])
    lap = (sparse.eye(len(v), format="csr") - graph)[:, use]
    support = A[:, use]
    # Fit a near-contact instead of giving opposed surfaces identical coordinates.
    weights = (54 * ramp(0.987, 0.91, r[q]) + 1.0) ** 2
    goal = np.c_[np.full(len(q), 0.018), np.zeros(len(q))]
    rhs = support.T @ (weights[:, None] * (goal - A @ v[:, 1:]))
    penalty = 2.4 * (lap.T @ lap) + 0.18 * sparse.eye(len(use))
    shift = sparse.linalg.spsolve(
        (support.T @ sparse.diags(weights) @ support + penalty).tocsc(), rhs
    )
    delta = np.zeros_like(v)
    delta[use, 1:] = shift
    return delta


def shape_bank(pos, smile, f, mm_per_unit):
    """Orthogonal controls for contact, pressure, vowel shape and the signed profile."""
    from base import target

    limit = limit_margin(f, len(pos))

    def unit(name):
        return target("faceunits/" + name + ".target")[: len(pos)] * mm_per_unit

    def both(name):
        return unit(name + "Left") + unit(name + "Right")

    neutral = close_surface(pos, f, limit)
    compressed = 0.26 * both("mouthPress")
    pressure = compressed + close_surface(pos + compressed, f, limit) - neutral
    # Fit at the top of the animated smile range, then interpolate in pose space.
    factor = 0.30
    smile_seal = (close_surface(pos + smile * factor, f, limit) - neutral) / factor
    # Resolve the non-linear change of correspondence when the corners
    # move together with a smile and a press.
    combo = (
        close_surface(pos + smile * factor + compressed, f, limit)
        - neutral
        - smile_seal * factor
        - (pressure - compressed)
    )
    return {
        "pressSmile": combo,
        "sealBase": neutral,
        "sealSmile": smile_seal,
        "speechPress": pressure,
        "mouthPucker": unit("mouthPucker"),
        "lipStretch": both("mouthStretch"),
        "lowerTuck": unit("mouthRollLower"),
    }


def tongue(v, teeth, lower):
    """Lift and advance a narrow blade, preserving the root and lateral margins."""
    mx = v[:, 2].max()
    tip = v[v[:, 2] > mx - 3.0]
    center = tip.mean(0)
    upper = teeth[(~lower) & (abs(teeth[:, 0]) < 7)]
    edge = upper[upper[:, 1] < upper[:, 1].min() + 3.0]
    # Keep the tip recessed from the cutting edge even at full extension.
    dy = np.clip(edge[:, 1].min() + 3.0 - center[1], 0, 28)
    dz = np.clip(edge[:, 2].min() - 5.0 - center[2], 0, 12)
    strength = ramp(mx - 28, mx - 2, v[:, 2]) * ramp(16, 6, abs(v[:, 0] - center[0]))
    return strength[:, None] * [0, dy, dz]
