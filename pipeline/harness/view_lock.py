"""Sequential inverse fitting with explicit budgets on earlier measurements.

Use one persistent ceiling per feature. A sequence of small steps cannot
consume the same margin repeatedly. Never certify a step with linearized
errors alone. The evaluator rerenders the data at the trial position.
"""

from dataclasses import dataclass
import numpy as np
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class Error:
    value: float
    margin: float

    def __post_init__(self):
        if (
            not np.isfinite([self.value, self.margin]).all()
            or self.value < 0
            or self.margin < 0
        ):
            raise ValueError("Check error or margin")


def update(prior, current):
    """Retain the best ceiling obtained for every protected measurement."""
    out = prior.copy()
    for key, reading in current.items():
        limit = reading.value + reading.margin
        out[key] = float(min(limit, out.get(key, np.inf)))
    return out


def damage(prior, current):
    if not prior.keys() <= current.keys():
        raise ValueError("A protected measurement disappeared")
    return {
        k: float(current[k].value - v)
        for k, v in prior.items()
        if current[k].value > v + 1.0e-10
    }


def backtrack(
    start,
    next_position,
    cost,
    allowed,
    *,
    scales=(1.0, 0.80, 0.58, 0.36, 0.19, 0.09, 0.04)
):
    """Test candidates against the current image and every earlier one.
    Keep the best admissible proposal, with the old position as fallback.
    """
    start = np.asarray(start, dtype=float)
    next_position = np.asarray(next_position, dtype=float)
    if (
        np.shape(start) != np.shape(next_position)
        or not (np.isfinite(start).all() and np.isfinite(next_position).all())
        or not all(0.0 < a <= 1.0 for a in scales)
    ):
        raise ValueError("Check proposal")
    trial = []
    best_value = initial = float(cost(start))
    if not np.isfinite(initial):
        raise ValueError("Nonfinite initial error")
    best = start
    scale = 0.0
    for fraction in scales:
        x = start + fraction * (next_position - start)
        value = float(cost(x))
        if not np.isfinite(value):
            raise ValueError("Nonfinite trial")
        if value >= best_value - 1.0e-8:
            continue
        conflicts = allowed(x)
        row = dict(fraction=fraction, loss=value)
        if conflicts:
            k = max(conflicts, key=conflicts.get)
            row.update(number=len(conflicts), largest=k, excess=float(conflicts[k]))
        else:
            best = x
            scale = fraction
            best_value = value
            row["number"] = 0
        trial.append(row)
    return best, dict(start=initial, end=best_value, accepted=scale, trials=trial)


def proposal(H, x, rows, previous=(), stiffness=3.0, stability=0.5):
    """Preserve prior observed screen directions while retaining freedom
    to move along a ray. Earlier views have no cost in unobserved areas.
    """
    if not (stiffness >= 0.0 and stability > 0.0) or not np.isfinite(x).all():
        raise ValueError("Check regularization")
    op, y = rows
    if op.shape != (len(y), len(x)) or H.shape != (len(x), len(x)):
        raise ValueError("Check inverse problem")
    lhs = op.T @ op + H
    rhs = op.T @ (y - op @ x) - H @ x
    if previous:
        for A, b in previous:
            lhs = lhs + (stiffness + 1.0) * (A.T @ A)
            rhs += A.T @ (b - A @ x)
    extra = stability * H
    lhs = (lhs + extra).tocsc()
    out = x + splu(lhs).solve(rhs)
    if not np.isfinite(out).all():
        raise ValueError("Invalid solution")
    return out
