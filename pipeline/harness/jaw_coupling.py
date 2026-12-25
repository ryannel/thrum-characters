"""Lower-face soft attachment to the evaluated mandible in a head-local frame.

Keep lip rings and the inner wall fixed. A gradient projection spreads the
change, with a robust saturation on displacement instead of locking every
surface point rigidly to bone. Measurements in nominal millimetres.
"""

import numpy as np
from scipy import sparse
from base import ramp
from inspection.face_orientation import compare
from harness.contour_fit import identify
from harness.sliding_contact import Bounds, Projection


def estimate(views):
    """Estimate sagittal travel from *changes* in support. Give each
    photograph one vote. Alternate camera trials bound sensitivity.
    """
    parts = []
    details = []
    for group in views:
        if not group:
            raise ValueError("Missing supported view")
        trials = []
        for jac, observed, actual in group:
            u, v = np.asarray(observed, float), np.asarray(actual, float)
            J = np.asarray(jac, float)
            if (
                J.shape != (2, 3)
                or u.shape != (9,)
                or v.shape != (9,)
                or not np.isfinite(u + v).all()
                or not np.isfinite(J).all()
            ):
                raise ValueError("Check screen directions and supports")
            theta = np.radians(np.arange(15.0, 80.0, 10.0))
            A = np.c_[np.cos(theta), np.sin(theta)] @ J[:, 1:]
            b = (u - v)[1:-1]
            trial = identify(list(zip(A, b)))
            residual = float(np.max(abs(b - A @ trial[1:])))
            if residual > 1.5:
                raise ValueError("Non-translating silhouette")
            trials.append(trial)
        spread = np.ptp(trials, axis=0)
        if max(spread) > 3:
            raise ValueError("Ambiguous camera")
        parts.append(np.median(trials, axis=0))
        details.append(dict(trials=np.asarray(trials).tolist(), span=spread.tolist()))
    if not parts or np.max(np.ptp(parts, axis=0)) > 3:
        raise ValueError("Contradictory or missing profile movements")
    xyz = np.mean(parts, axis=0)
    if np.linalg.norm(xyz) > 10:
        raise ValueError("Outside local fit")
    return xyz, details


def correction(
    rest,
    live,
    jaw,
    span,
    seam,
    fixed,
    skin,
    *,
    mix=0.72,
    limit=0.48,
    smooth=6.0,
    observation=None
):
    if (
        rest.ndim != 2
        or rest.shape[1] != 3
        or rest.shape != live.shape
        or fixed.dtype != bool
        or fixed.shape != (len(rest),)
        or np.shape(seam) != (3,)
        or not np.isfinite(rest + live - seam).all()
        or not 42.0 < span < 88.0
        or not 0 < mix <= 1.0
        or not 0.1 <= limit <= 0.65
        or not 0 < smooth < 120
    ):
        raise ValueError("Check jaw fit and scale")
    x, y, z = ((rest - seam) * 63.0 / span).T
    mobile = (abs(x) < 54) & (z > -70) & (y < -6) & (y > -79) & ~fixed
    if not mobile.any():
        raise ValueError("Missing soft attachment")
    edges = skin[mobile[skin].any(1)]
    active = (
        ramp(40.0, 11, abs(x))
        * ramp(-60, -29, z)
        * ramp(-10, -24, y)
        * ramp(-73, -47, y)
        * mobile
    )
    if not np.any(active > 0.25):
        raise ValueError("Missing chin")
    goal = jaw.transport(rest) - live
    if observation is not None:
        indices, shift = observation
        if (
            indices.ndim != 1
            or indices.dtype.kind not in "ui"
            or len(np.unique(indices)) < 3
            or indices.max() >= len(rest)
            or indices.min() < 0
            or np.min(active[indices]) < 0.5
            or np.shape(shift) != (3,)
            or not np.isfinite(shift).all()
        ):
            raise ValueError("Check chin anchors")
        # Follow the measured relative motion over the chin pad. Allow the
        # articulated prior to carry the remaining rotation about its centre.
        deviation = goal - goal[indices].mean(0)
        goal = shift + 0.25 * deviation
    m = np.linalg.norm(goal, axis=1) * 63.0 / span
    goal = goal * (np.minimum(8.0 / np.maximum(m, 0.1), 1.0) * active * mix)[:, None]
    bounds = Bounds(sparse.csr_matrix((0, mobile.sum() * 3)), np.empty(0))
    obj = Projection(
        live[None],
        edges,
        mobile,
        bounds,
        0.23 + 1.6 * active,
        smooth=smooth * span**2 / 63**2,
        limit=limit,
        penalty=(11.0, 3.0),
    )
    out, info = obj.solve(goal[None], iterations=250 if observation is None else 1450)
    transform = compare(live, live + out[0], edges)
    info.update(
        cosine=float(transform.normal_cosine.min()),
        area=float(transform.area_ratio.min()),
    )
    if (
        info["max_gradient"] > limit + 0.018
        or info["cosine"] < 0.60
        or info["area"] < 0.32
    ):
        raise ValueError("Unresolved chin strain", info)
    return out[0], info
