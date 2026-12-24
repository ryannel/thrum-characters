"""Sample a shared lip release curve over a convex expression bank.

Starting and ending with a sealed mouth can be safe while linear interpolation
of differently rotated surfaces passes one lip through the other. Fit an
editable passive motion, identically zero at either end of each arc.
"""

import numpy as np
from scipy.optimize import minimize, LinearConstraint
from harness.occlusal_slide import bell


def release(v):
    from lip_rings import BOOTH
    from harness.labial_window import spread

    # Positive up on the upper lip, negative on the lower. Preserve the
    # common corner and carry the release back onto the inside of the lip.
    target = v.copy()
    row = np.array([0.56, 0.91, 1.0, 1.0, 0.79, 0.55, 0.33, 0.13, 0.04, 0.0, 0.0])
    sign = np.array([1.0] * 9 + [0.94, 0.76, 0.44, 0.0, -0.64, -0.91] + [-1.0] * 5)
    for indices in BOOTH:
        target[indices, 1] += 0.5 * row[:, None] * sign
    return spread(v, target)


def floor(variables, edges):
    """Minimum squared actuator amplitudes covering all mid-travel deficits."""
    if len(variables) != len(set(variables)) or not variables:
        raise ValueError("Check channels")
    n = len(variables)
    if not edges:
        return dict.fromkeys(variables, 0.0)
    A = np.zeros((len(edges), n))
    for i, ((a, b), d) in enumerate(edges.items()):
        if a == b or d < 0 or not np.isfinite(d):
            raise ValueError("Check arc")
        for j in (a, b):
            if j is not None:
                A[i, variables.index(j)] = 1.0
    rhs = np.array(list(edges.values()))
    res = minimize(
        lambda x: (0.5 * x @ x, x),
        np.full(n, rhs.max()),
        jac=True,
        constraints=[LinearConstraint(A, rhs, np.inf)],
        bounds=[(0.0, None)] * n,
        method="SLSQP",
        options=dict(ftol=1.0e-11),
    )
    if not res.success or (A @ res.x < rhs - 1.0e-7).any():
        raise ValueError("Check release floor")
    return {k: float(w) if w > 1.0e-6 else 0.0 for k, w in zip(variables, res.x)}


def fit(states, unit, check, steps=12, limit=1.6):
    """Fit one scalar per control. Verify every arc with the final sum."""
    if None not in states or steps < 4 or limit <= 0:
        raise ValueError("Need rest and interior samples")
    shapes = dict(states)
    names = list(shapes)
    for name in names:
        if not check(shapes[name]):
            raise ValueError(f"Repair endpoint {name} first")
    edges = {}

    def sample():
        for i, k in enumerate(names):
            for other in names[:i]:
                for t in np.arange(1, steps, dtype=float) / steps:
                    yield k, other, t, (1 - t) * shapes[k] + t * shapes[other]

    for k, j, t, v in sample():
        low = edges.get((k, j), 0.0)
        scale = bell(t)
        if check(v + unit * (scale * low)):
            continue
        hi = limit
        if not check(v + unit * (scale * hi)):
            raise ValueError(f"Cannot clear at {k}/{j} on {t}")
        for _ in range(9):
            mid = 0.5 * (low + hi)
            if check(v + unit * (scale * mid)):
                hi = mid
            else:
                low = mid
        edges[k, j] = min(limit, hi * 1.12 + 0.05)
    gains = floor([k for k in names if k is not None], edges)
    for k, j, t, v in sample():
        if not check(v + unit * bell(t) * (gains.get(k, 0.0) + gains.get(j, 0.0))):
            raise ValueError(f"Release caused another contact at {k}/{j} on {t}")
    return gains, edges
