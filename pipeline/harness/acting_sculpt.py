"""Expression corrections in millimetres, relative to a posed armature.

Predict the missing motion on points interpolated on the limit surface.
Extend the same correction through the lip volume. Keep the two sides
separate when the mouth opens. The rigid arches never receive this field.
"""

import numpy as np
from scipy.spatial.distance import cdist
from harness.performance import basis
from harness.elastic import limit_operator
from harness.rebase import local_fit, safe_step
from base import ramp


def smooth_points(pos, dy, weight, query, radius=17.0, ridge=0.106):
    if (
        len(pos) < 1
        or dy.shape != pos.shape
        or weight.shape != (len(pos),)
        or np.any(weight <= 0)
        or not np.isfinite(weight).all()
        or not np.isfinite(pos + dy).all()
        or not np.isfinite(query).all()
        or radius <= 0.0
        or ridge <= 0.0
    ):
        raise ValueError("Check pose observations")

    def kernel(x):
        d = cdist(x, pos) / radius
        return np.exp(-0.5 * d * d) + 0.38 * np.exp(-2.0 * d * d)

    cost = kernel(pos) + np.diag(ridge / (weight**2))
    coeff = np.linalg.solve(cost, dy)
    return kernel(query) @ coeff


def evaluate(raw, cam, state):
    names = raw["names"].tolist()
    weights = np.array([state.get(name, 0.0) for name in names])
    change = np.einsum("i,ijk->jk", weights, raw["fields"])
    p = raw["v"] + change
    L = limit_operator(raw["q"], len(p))
    return p, L


def broad(raw, cam, state, delta, radius=17.0, ridge=0.106, amount=0.89):
    data = basis(raw, cam)
    bank, neutral, _, _ = data
    v = raw["v"]
    p, L = evaluate(raw, cam, state)
    target = bank.target(delta)
    pos = bank.sample(L @ p)
    diff = cam.project(pos)[:, :2] - cam.project(neutral)[:, :2]
    error = target - diff * raw["pitch"]
    # Constrain only what the front photograph actually measures. The
    # minimum-norm lift is almost entirely parallel to the image plane.
    J = cam.differential(pos) * raw["pitch"]
    change = (np.linalg.pinv(J) @ error[..., None])[:, :, 0]
    scale = np.array(
        [
            {
                "corner": 1.55,
                "rim": 0.9,
                "cheek": 0.49,
                "brow": 0.63,
                "lid": 0.15,
                "jaw": 0.82,
                "nose": 0.52,
                "lip": 0.96,
            }[k]
            for k in bank.labels
        ]
    )
    # No pull on the globe or the lid contact at any stage.
    centre = v[133]
    band = ramp(v[747, 1] - 45.0, v[747, 1] - 4.0, v[:, 1]) * ramp(
        centre[1] + 98.0, centre[1] + 43.0, v[:, 1]
    )
    band *= ramp(centre[2] - 84.0, centre[2] - 27.0, v[:, 2])
    eyes = raw["limit"][raw["rings"]].mean(1)
    gap = np.min(cdist(v, eyes), axis=1)
    band *= ramp(15.0, 25.0, gap)
    near = band > 0
    shift = np.zeros_like(v)
    shift[near] = (
        smooth_points(pos, change, scale, p[near], radius, ridge)
        * band[near, None]
        * amount
    )
    return shift, dict(before=bank.error(error))


def project_patch(v, q, shift, floor=0.5, steps=16):
    """Repair a local proposal by projecting active area inequalities.

    Opposite diagonals and the smoothed limit are both constrained. A
    reaction only touches vertices in the active triangle's stencil.
    Re-linearize and re-test the whole mesh after each update.
    """
    from scipy import sparse
    from harness.elastic import all_halves
    from harness.surface import ratio, dot, oriented_area

    if (
        not (0.0 < floor < 1.0)
        or shift.shape != v.shape
        or not np.isfinite(shift).all()
    ):
        raise ValueError("Check area constraints")
    f = all_halves(q)
    out = shift.copy()
    L = limit_operator(q, len(v))
    sites = [(v, sparse.eye(len(v), format="csr")), (L @ v, L)]
    for _ in range(steps):
        blocks = []
        goals = []
        for base, M in sites:
            moved = base + M @ out
            r = ratio(base, moved, f)
            active = r < floor + 0.016
            if not active.any():
                continue
            tri = f[active]
            ref = oriented_area(base, tri)
            axis = ref / np.maximum(1.0e-24, dot(ref, ref)[:, None])
            a, b, c = moved[tri].transpose(1, 0, 2)
            grad = np.stack(
                [np.cross(b - c, axis), np.cross(c - a, axis), np.cross(a - b, axis)], 1
            )
            local = sparse.csr_matrix(
                (
                    grad.ravel(),
                    (
                        np.arange(len(tri)).repeat(9),
                        (tri[:, :, None] * 3 + np.arange(3)).ravel(),
                    ),
                ),
                shape=(len(tri), len(v) * 3),
            )
            if M is L:
                # Avoid a large Kronecker product on the whole body.
                axes = [local[:, k::3] @ M for k in range(3)]
                local = sparse.hstack(axes, format="csr")[
                    :, np.arange(3 * len(v)).reshape(3, -1).T.ravel()
                ]
            blocks.append(local)
            goals.append(floor + 0.052 - r[active])
        if not blocks:
            break
        A = sparse.vstack(blocks, format="csr")
        diag = np.sqrt(np.maximum(A.multiply(A).sum(1).A1, 1.0e-14))
        B = sparse.diags(1.0 / diag) @ A
        y = np.concatenate(goals) / diag
        corr = sparse.linalg.lsmr(
            B, y, damp=0.06, atol=1.0e-8, btol=1.0e-8, maxiter=96
        )[0]
        out += corr.reshape(-1, 3)
    return out


def safe(raw, cam, state, delta, proposal, minimum=0.5, project=False):
    q = raw["q"]
    p, L = evaluate(raw, cam, state)
    bank, neutral, _, _ = basis(raw, cam)
    # Test the correction on top of the original motion, never relative to
    # the unposed face. The jaw can quite legitimately turn a normal.
    if project:
        move = project_patch(p, q, proposal, minimum)
    else:
        move, weights = local_fit(p, q, proposal, minimum + 0.08)
    gain, floor = safe_step(p, q, move, minimum)
    move *= gain
    before = bank.sample(L @ p)
    new = bank.sample(L @ (p + move))
    goal = cam.project(neutral)[:, :2] + bank.target(delta) / raw["pitch"]

    def score(x):
        return bank.error((cam.project(x)[:, :2] - goal) * raw["pitch"])

    return move, dict(
        before=score(before),
        after=score(new),
        gain=float(gain),
        max_mm=float(np.linalg.norm(move, axis=1).max()),
        area=float(floor),
    )
