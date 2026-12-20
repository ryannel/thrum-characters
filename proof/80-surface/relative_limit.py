"""Limit a change in direction in a frame following the nearby surface.

Multiplying absolute world displacement by a position-dependent scalar can
give a translation a nonzero gradient. Diffuse only differences of velocity
along connected edges. A pinned sample must be named explicitly. Keep the
best proposal on the complete mesh, with the original safety checks after it.
"""

import numpy as np
from depth.shell.surface import average
from depth.shell.turns import bends


def limit(v, t, delta, *, angle=76.0, spread=4, fixed=None):
    if (
        not 0.0 < angle <= 90.0
        or spread < 0
        or v.shape != delta.shape
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Invalid local motion or curvature limit")
    if fixed is not None and (
        fixed.dtype != np.bool_ or fixed.shape != (len(v),) or delta[fixed].any()
    ):
        raise ValueError("Motion at an immobile vertex")
    bound = np.cos(np.radians(angle))
    trial = bends(v + delta, t)
    if np.min(trial) >= bound:
        return delta, 0
    before = bends(v, t)
    goal = np.minimum(before, bound)
    bad = trial < goal
    if not bad.any():
        return delta, 0
    g = average(t, len(v))
    seed = np.zeros(len(v), "f")
    seed[t[bad].ravel()] = 1.0
    for _ in range(spread):
        seed = np.maximum(seed, g @ seed)
    if fixed is not None:
        seed[fixed] = 0.0
    idx = np.flatnonzero(seed)
    weight = (0.62 * seed[idx] ** 0.5)[:, None]
    local = g[idx].astype(float)
    norm = np.asarray(local.sum(1))

    # Restrict data movement to the neighbourhood, evaluate on every face.
    def severity(d):
        penalty = np.maximum(0.0, goal - d)
        return int(np.sum(d < 0)), float(np.max(penalty)), float(penalty @ penalty)

    best = delta
    cost = severity(trial)
    work = np.array(delta, dtype=float)
    for count in range(max(spread, 2)):
        change = local @ work / norm - work[idx]
        work[idx] += weight * change
        candidate = work.astype(delta.dtype)
        score = severity(bends(v + candidate, t))
        if score < cost:
            best = candidate
            cost = score
            if score[1] == 0.0:
                break
    return best, int(bad.sum())
