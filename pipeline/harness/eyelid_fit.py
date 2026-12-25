"""Identify blink, widening and lower-lid lift from rendered apertures.

The input curves are sampled over a *fixed* range in shared camera rays.
A trained blendshape classifier is not a measurement of eyelid travel.
"""

from itertools import product
import numpy as np
from scipy.optimize import lsq_linear

CHANNELS = ("eyeBlink", "eyeWide", "eyeSquint")
SIDES = ("Right", "Left")


def curve(mask, columns, step):
    """First and last visible rows. An occluded column is missing, never zero."""
    if (
        mask.ndim != 2
        or mask.dtype != bool
        or columns.ndim != 1
        or columns.dtype.kind not in "iu"
        or len(columns) < 3
        or columns.min() < 0
        or columns.max() >= mask.shape[1]
        or not 0.02 < step < 0.5
    ):
        raise ValueError("Check aperture sampling")
    strip = mask[:, columns]
    y = np.stack([strip.argmax(0), len(strip) - 1 - strip[::-1].argmax(0)], 1).astype(
        float
    )
    y[strip.sum(0) < 2] = np.nan
    return (y - (len(strip) - 1) * 0.5) * step


def central(neutral, n=13):
    if neutral.ndim != 2 or neutral.dtype != bool or n < 5 or n % 2 == 0:
        raise ValueError("Check neutral opening")
    u = np.flatnonzero(neutral.sum(0) >= 3)
    if len(u) < n:
        raise ValueError("No neutral exposure")
    return np.rint(u[0] + np.linspace(0.20, 0.80, n) * (u[-1] - u[0])).astype(int)


def pack(weights):
    p = np.asarray([[weights.get(k + s, 0.0) for k in CHANNELS] for s in SIDES], float)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Check open-eye prior")
    return p


def changed(weights, x):
    if x.shape != (2, 3) or not np.all((0 <= x) & (x <= 1)):
        raise ValueError("Check control values")
    result = weights.copy()
    for i, s in enumerate(SIDES):
        for j, k in enumerate(CHANNELS):
            result.pop(k + s, None)
            if x[i, j] > 1.0e-6:
                result[k + s] = float(x[i, j])
    return result


def estimate(target, repeat, base, bank, prior, *, regular=0.34, tie=0.57):
    """Finite differences per eye. Resolve closure vs widening as alternatives."""
    if (
        target.ndim != 3
        or target.shape[0] != 2
        or target.shape[1] < 5
        or target.shape[2] != 2
        or repeat.shape != target.shape
        or base.shape != target.shape
        or bank.shape != (*target.shape, 3)
        or prior.shape != (2, 3)
        or not np.all((0 <= prior) & (prior <= 1))
        or not 0 < regular <= 10
        or not 0 <= tie <= 10
    ):
        raise ValueError("Check eyelid measurements")
    reliable = np.isfinite(target + repeat + base + bank.sum(-1)) & (
        np.abs(target - repeat) < 2.2
    )
    if np.any(np.sum(np.all(reliable, axis=2), axis=1) < target.shape[1] * 0.6):
        return None
    goal = (target + repeat) * 0.5
    scale = 1.0 / np.sqrt(1.0 + ((target - repeat) / 0.85) ** 2)
    active = len(scale[reliable])
    W = np.sqrt((2.0 * 2.0) / active) * scale[reliable]
    r = (goal - base)[reliable]
    rays = np.broadcast_to(np.arange(2)[:, None, None], target.shape)[reliable]
    A = bank[reliable]
    A = np.hstack([A * (rays[:, None] == i) for i in range(2)])
    sides = np.column_stack([np.eye(3), -np.eye(3)])
    # Keep both eyes independent, softly favouring changes shared by both.
    M = np.vstack((A * W[:, None], regular * np.eye(6), tie * sides))
    y = np.r_[r * W, regular * prior.ravel(), np.zeros(3)]
    result = None
    for signs in product([0, 1], repeat=2):
        ix = np.array([signs[0], 2, signs[1] + 3, 5])
        upper = np.array([0.50, 1.0, 1.0, 0.50, 1.0, 1.0])[ix]
        sol = lsq_linear(
            M[:, ix], y, bounds=(np.zeros(4), upper), method="bvls", tol=1.0e-9
        )
        if not sol.success:
            raise ValueError("Eye fit failed")
        x = np.zeros(6)
        x[ix] = np.clip(sol.x, 0, upper)
        loss = np.linalg.norm(M @ x - y)
        if result is None or loss < result[0]:
            result = loss, x
    return result[1].reshape(2, 3)


def fit(weights, target, repeat, evaluate, *, steps=(0.35, 0.95, 0.8), **kw):
    """Probe the moving rig. Verify the proposed coefficients against the same rays.

    Each trial evaluates both eyes in one call. The numerical model assumes that
    each local control acts on only its own eye. Replayed errors are authoritative.
    """
    prior = pack(weights)

    def probe(q):
        y = evaluate(changed(weights, q))
        if y.shape != target.shape:
            raise ValueError("Check sampled eye columns")
        return y

    start = probe(prior)
    zero = np.zeros_like(prior)
    base = probe(zero)
    cols = []
    if len(steps) != 3 or not all(0.01 <= s <= 1 for s in steps):
        raise ValueError("Check response steps")
    for j, u in enumerate(steps):
        x = zero.copy()
        x[:, j] = u
        cols.append((probe(x) - base) / u)
    bank = np.stack(cols, -1)
    estimate_x = estimate(target, repeat, base, bank, prior, **kw)
    common = np.isfinite(start + target + repeat) & (np.abs(target - repeat) < 2.2)
    if estimate_x is None or np.any(
        common.sum((1, 2)) < 0.6 * np.prod(start.shape[1:])
    ):
        return weights.copy(), dict(status="insufficient")

    def error(curves):
        z = curves - (target + repeat) * 0.5
        if not np.isfinite(z[common]).all():
            return None
        return np.array(
            [np.sqrt(np.mean(a[good] ** 2)) for a, good in zip(z, common, strict=True)]
        )

    old = error(start)
    new = error(probe(estimate_x))
    accept = bool(
        new is not None
        and np.linalg.norm(new) < np.linalg.norm(old)
        and max(new - old) < 0.16
    )
    return (changed(weights, estimate_x) if accept else weights.copy()), dict(
        status="updated" if accept else "kept",
        prior=prior.tolist(),
        fitted=estimate_x.tolist(),
        before=old.tolist(),
        proposed=None if new is None else new.tolist(),
        samples=common.sum((1, 2)).tolist(),
    )
