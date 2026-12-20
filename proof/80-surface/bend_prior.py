"""Remove unsupported, abrupt changes in curvature measured in world units.

Measure turning over the surface, even where points are packed against a
crease or where the opposite side of a fold is close in Euclidean space.
Keep shape supported in registered pixels. Never use a named part or box.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from base import unit, ramp
from depth.shell.deform import metrics
from depth.shell.surface import normals
from depth.shell.normal_fit import scalar
from depth.shell.outline import constraints
from depth.shell.evidence import render, share
from depth.shell.match import dot
from depth.shell.field_axis import field_axis


def evidence(v, t, n, images, span, *, pitch, low, high):
    support = np.zeros(len(v), "f")
    signal = np.zeros(len(v), "f")
    disagree = np.zeros(len(v), "f")
    for e in images:
        c, m, sdf, z, target, valid, ratio = constraints(e, pitch * span)
        a = render(v, t, n, c, m.shape)
        weight = (m & (valid > 0.55) & a[2]).astype("f")
        weight *= ramp(0.04, 0.64, a[0][:, :, 2])
        # Every camera votes at the nearest physical hit. Keep the
        # strongest independent support rather than averaging directions.
        error = ramp(
            np.cos(np.deg2rad(low)), np.cos(np.deg2rad(high)), dot(a[0], target)
        )
        mass = np.zeros((len(v), 2))
        share(mass, a, np.stack([error, weight * 0.0 + 1.0], -1), weight, t)
        confidence = ramp(0.015, 0.38, mass[:, 1] / (pitch / 0.006) ** -2)
        match = mass[:, 0] / np.maximum(0.00001, mass[:, 1])
        support = np.maximum(support, confidence * (1.0 - match))
        signal = np.maximum(signal, confidence)
        disagree = np.maximum(disagree, confidence * match)
    return support, signal, disagree


def heat(v, t, span):
    area, lap = metrics(v / span, t)
    area = np.maximum(area, 1.0e-10).astype("f")
    lap = lap.astype("f")

    def smooth(signal, radius, count=1):
        # Backwards Euler steps of the surface heat equation.
        A = sparse.diags(area, format="csr") + (radius**2 / (2.0 * count)) * lap
        P = sparse.diags(1.0 / A.diagonal(), format="csr")

        def one(u):
            x = u.astype("f")
            for _ in range(count):
                x, info = cg(A, area * x, M=P, x0=x, rtol=2.0e-5, maxiter=96)
                if info < 0 or not np.isfinite(x).all():
                    raise ValueError("Smoothing failed")
            return x

        if signal.ndim == 1:
            return one(signal)
        return np.column_stack([one(c) for c in signal.T])

    return smooth


def round_field(
    v,
    t,
    images,
    span,
    *,
    radius=0.077,
    pitch=0.006,
    low=11.0,
    high=32.0,
    turn=0.145,
    full=0.38,
    protect=0.90,
    gate=0.03,
    shrink=0.75,
    limit=0.036,
    regularity=0.20,
    front=0.4,
    guard=0.74,
):
    n = normals(v, t)
    smooth = heat(v, t, span)
    support, observed, error = evidence(
        v, t, n, images, span, pitch=pitch, low=low, high=high
    )
    supported, seen, wrong = smooth(
        np.column_stack([support, observed, error]), radius * 0.64
    ).T
    mean = smooth(n, radius)
    energy = 1.0 - np.minimum(1.0, np.linalg.norm(mean, axis=1))
    thickness = ramp(turn, full, energy)
    # A perfectly reproduced capture does not move.
    uncertain = ramp(gate, 0.42, wrong)
    influence = thickness * uncertain * (1.0 - protect * ramp(0.08, 0.72, supported))
    broad = field_axis(v, t, regularity * span) if front else None
    if front:
        influence *= 1.0 - guard * ramp(front, 0.85, broad @ images[0].camera.R[2])
    if not influence.any():
        return np.zeros_like(v), dict(affected=0)
    influence = smooth(influence, radius * 0.46)
    center = smooth(v - v.mean(0), radius, 2) + v.mean(0)
    change = center - v
    # Subtract the coherent contraction of a smooth convex region.
    mean_n = unit(mean)
    amount = scalar(change, mean_n)
    coarse = smooth(amount, radius * 1.1)
    amount -= shrink * coarse
    delta = mean_n * (limit * span * np.tanh(amount / (limit * span)))[:, None]
    return delta * influence[:, None], dict(
        active=int((influence > 0.1).sum()), peak=float(influence.max())
    )
