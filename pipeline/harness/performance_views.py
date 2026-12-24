"""Neutral-relative multiview performance in millimetres on a material chart.

The camera is fixed at rest. Each view is an observation of one performance.
Unknown depth is shared between cameras and regularised in posed 3-space.
"""

from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from base import ramp
from harness.elastic import limit_operator
from harness.stage import Lens
from harness.performance import basis


@dataclass(frozen=True)
class Measurement:
    lens: Lens
    pitch: float
    delta: np.ndarray
    weight: float = 1.0

    def __post_init__(self):
        if (
            self.delta.shape != (478, 2)
            or not np.isfinite(self.delta).all()
            or self.pitch <= 0
            or self.weight <= 0
            or not np.isfinite([self.pitch, self.weight]).all()
        ):
            raise ValueError("Check capture registration")


def alternatives(reference, base, banks):
    """Project the same registered model in all available landmark cameras."""
    rel = base - reference
    result = {}
    for name, (bank, view) in banks.items():
        uv = view.lens.project(reference)[:, :2]
        obj = view.lens.project(reference + rel)[:, :2]
        result[name] = bank.error((obj - uv) * view.pitch - bank.target(view.delta))
    return result


def spatial(
    centers,
    axes,
    goal,
    weight,
    query,
    *,
    radius=15.0,
    prior=0.078,
    huber=2.0,
    iterations=5
):
    """Robust kernel regression with arbitrary per-sample directional sensors."""
    if (
        centers.shape != axes.shape
        or centers.ndim != 2
        or centers.shape[1] != 3
        or weight.shape != goal.shape
        or goal.shape != (len(centers),)
        or not len(goal)
        or np.any(weight <= 0)
        or not np.isfinite(centers + axes).all()
        or not np.isfinite(weight + goal).all()
        or min(radius, prior, huber, iterations) <= 0
        or not np.isfinite(query).all()
    ):
        raise ValueError("Invalid spatial observations")

    def kernel(dist2):
        return np.exp(-0.5 * dist2) + 0.32 * np.exp(-2.0 * dist2)

    # Each datum measures a directional component, not a 3-vector. This
    # zero-mean prior leaves the null space of the cameras near the input rig.
    points, index = np.unique(centers, axis=0, return_inverse=True)
    index = index.ravel()
    K = kernel(cdist(points, points, "sqeuclidean") / radius**2)
    gram = K[index[:, None], index[None, :]] * (axes @ axes.T)
    robust = np.ones(len(weight))
    for _ in range(iterations):
        alpha = solve(
            gram + np.diag(prior / weight / robust),
            goal,
            assume_a="pos",
            check_finite=False,
        )
        error = gram @ alpha - goal
        robust = np.minimum(1.0, huber / np.maximum(np.abs(error), 1.0e-8))
    coeff = np.zeros_like(points, dtype=float)
    np.add.at(coeff, index, axes * alpha[:, None])
    result = np.empty_like(query, dtype=float)
    for i in range(0, len(query), 1024):
        result[i : i + 1024] = (
            kernel(cdist(query[i : i + 1024], points, "sqeuclidean") / radius**2)
            @ coeff
        )
    return result


def view_rows(bank, reference, posed, views, *, pair=0.68, front=3.0):
    """Less support for off-axis observations on the hidden half of the head."""
    center = reference[bank.labels == "corner", 0].mean()
    weights = dict(
        corner=1.72, lip=0.93, rim=1.0, cheek=0.42, chin=0.62, jaw=0.70, nose=0.43
    )
    area = np.array([weights.get(k, 0.0) for k in bank.labels])
    dx = reference[:, 0] - center
    for name, obs in views.items():
        lens, pitch = obs.lens, obs.pitch
        d = bank.target(obs.delta)
        pred = (lens.project(posed) - lens.project(reference))[:, :2] * pitch
        J = lens.differential(posed) * pitch
        angle = abs(lens.R[2, 0])
        visible = ramp(-0.53, 0.08, np.sign(lens.R[2, 0]) * dx / 33.0)
        confidence = area * obs.weight
        if name == "front":
            confidence *= front
        elif angle > 0.24:
            confidence *= 0.052 + 0.948 * visible
        # A steep vertical view has strong scale drift at the far eye.
        elif abs(lens.R[2, 1]) > 0.25:
            confidence *= 0.61
        keep = confidence > 1.0e-8
        pos = posed[keep]
        shape = J[keep]
        target = (d - pred)[keep]
        value = confidence[keep]
        if name != "front":
            # Depth comes mainly from horizontal shift on an oblique camera
            # and from vertical shift when looking up at the jaw.
            sensitivity = np.abs(shape[:, :, 2])
            w = value[:, None] * (0.19 + 0.81 * np.clip(sensitivity / 0.45, 0, 1))
        else:
            w = np.broadcast_to(value[:, None], target.shape)
        yield pos.repeat(2, axis=0), shape.reshape(-1, 3), target.ravel(), w.ravel()
        if angle > 0.24 and pair > 0:
            other = pos.copy()
            other[:, 0] = 2 * center - other[:, 0]
            yield other.repeat(2, axis=0), (shape * [-1.0, 1.0, 1.0]).reshape(
                -1, 3
            ), target.ravel(), w.ravel() * pair


def solve_form(
    raw,
    cam,
    base,
    views,
    *,
    extra=(),
    radius=15.0,
    prior=0.078,
    pair=0.68,
    amount=1.0,
    front=3.0,
    huber=2.0
):
    if "front" not in views or len(views) < 2:
        raise ValueError("Need front and a second measurement")
    bank, neutral, *_ = basis(raw, cam)
    L = limit_operator(raw["q"], len(base))
    p = bank.sample(L @ base)
    parts = list(view_rows(bank, neutral, p, views, pair=pair, front=front))
    parts.extend(extra)
    centers, axes, goal, weight = [
        np.vstack(x) if x[0].ndim == 2 else np.concatenate(x) for x in zip(*parts)
    ]
    # Keep the orbit, rear oral wall and neck out of the lip solve.
    tip = raw["limit"][294]
    chin = raw["limit"][747]
    rest = raw["limit"]
    gate = ramp(chin[1] - 46.0, chin[1] - 4.0, rest[:, 1]) * ramp(
        tip[1] + 35.0, tip[1] - 1.0, rest[:, 1]
    )
    gate *= ramp(tip[2] - 114.0, tip[2] - 52.0, rest[:, 2])
    gate *= ramp(87.0, 54.0, abs(rest[:, 0] - tip[0]))
    eyes = rest[raw["rings"]].mean(1)
    gate *= ramp(18.0, 30.0, cdist(rest, eyes).min(1))
    use = gate > 1.0e-6
    shift = np.zeros_like(base)
    shift[use] = (
        spatial(
            centers,
            axes,
            goal,
            weight,
            base[use],
            radius=radius,
            prior=prior,
            huber=huber,
        )
        * gate[use, None]
        * amount
    )
    bags = {k: (bank, row) for k, row in views.items()}
    new = bank.sample(L @ (base + shift))
    return shift, dict(
        before=alternatives(neutral, p, bags),
        after=alternatives(neutral, new, bags),
        maximum=float(np.linalg.norm(shift, axis=1).max()),
        observations=len(goal),
        corner=(new[bank.labels == "corner"] - p[bank.labels == "corner"]).tolist(),
    )


def stiffen(base, move, ids, core=6.0, outer=20.0):
    """Extend a common motion through a narrow near-contact fold."""
    from scipy.spatial import cKDTree

    direction = move.copy()
    centers = base[ids]
    distance, _ = cKDTree(centers).query(base)
    use = np.flatnonzero(distance < outer)
    # Compact weights avoid sharing displacement between separate creases.
    D = cdist(base[use], centers)
    a = np.exp(-0.5 * (D / 10.0) ** 2)
    b = a @ move[ids] / a.sum(1, keepdims=True)
    direction[use] += (b - move[use]) * ramp(outer, core, distance[use])[:, None]
    return direction
