"""Preserve width across joint folds on the cage and the limit surface simultaneously."""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from base import unit, catmull, triangles, ramp
from harness.surface import adjacency, surface_spacing, dot


def all_halves(q):
    """Both possible diagonals, including the one a game exporter may choose."""
    return np.vstack([triangles(q), triangles(np.roll(q, 1, 1))])


def limit_operator(q, n):
    i = q.ravel()
    j = np.roll(q, -1, axis=1).ravel()
    k = np.roll(q, -2, axis=1).ravel()
    d = np.bincount(i, minlength=n).astype(float)
    if np.any(d == 0):
        raise ValueError("Isolated point")
    A = sparse.csr_matrix(
        (np.tile([4.0, 1.0], len(i)), (i.repeat(2), np.c_[j, k].ravel())), shape=(n, n)
    )
    return (sparse.diags(1.0 / (d * (d + 5))) @ (A + sparse.diags(d**2))).tocsr()


def jacobian(p, t):
    """Linear map from vertex positions to two 3D vectors per triangle."""
    a, b, c = p[t].transpose(1, 0, 2)
    u = b - a
    w = c - a
    h = np.linalg.norm(u, axis=1)
    if not (h >= 1.0e-10).all():
        raise ValueError("Degenerate edge")
    x = dot(u, w) / h
    y = np.linalg.norm(w - (u / h[:, None]) * x[:, None], axis=1)
    if not (y >= 1.0e-10).all():
        raise ValueError("Degenerate triangle")
    row1 = np.c_[-1.0 / h, 1.0 / h, np.zeros(len(h))]
    row2 = np.c_[(x / h - 1.0) / y, -x / (h * y), 1.0 / y]
    J = sparse.csr_matrix(
        (
            np.stack([row1, row2], axis=1).ravel(),
            (np.arange(2 * len(t)).repeat(3), t.repeat(2, axis=0).ravel()),
        ),
        shape=(len(t) * 2, len(p)),
    )
    return J, h * y * 0.5


def stretches(M):
    u, v = M[::2], M[1::2]
    h, j, k = dot(u, u), dot(u, v), dot(v, v)
    eps = 1.0e-18
    diff = np.sqrt((h - k) ** 2 + 4 * j * j + eps)
    low = np.maximum(0.5 * (h + k - diff), eps) ** 0.5
    high = np.maximum(0.5 * (h + k + diff), eps) ** 0.5
    return low, high, 0.5 * (1.0 - (h - k) / diff), -j / diff


def penalty(M, weight, normal, floor, ceiling=1.65):
    """Hinged stretch penalty, plus an oriented barrier near an inversion."""
    low, high, xx, xy = stretches(M)
    p = np.minimum(low - floor, 0.0)
    q = np.maximum(high - ceiling, 0.0)
    # Derivative in the eigenspaces of the symmetric two-dimensional metric.
    s = p / low
    r = q / high
    a = xx * s + (1.0 - xx) * r
    b = xy * (s - r)
    d = (1.0 - xx) * s + xx * r
    u, v = M[::2], M[1::2]
    area = dot(np.cross(u, v), normal)
    error = np.minimum(area - np.minimum(0.11, 0.38 * floor), 0.0)
    value = 0.5 * float(weight @ (p * p + q * q + 1.6 * error**2))
    grad = np.empty_like(M)
    grad[::2] = weight[:, None] * (
        a[:, None] * u + b[:, None] * v + (1.6 * error)[:, None] * np.cross(v, normal)
    )
    grad[1::2] = weight[:, None] * (
        d[:, None] * v + b[:, None] * u + (1.6 * error)[:, None] * np.cross(normal, u)
    )
    return value, grad


def regions(v, rest, q, bones, *, adaptive=False):
    """Locate a compressed fold near an articulation in any height and frame."""
    t = all_halves(q)
    J, h = jacobian(rest, t)
    low, high, *_ = stretches(J @ v)
    eligible = np.zeros(len(v), bool)
    for side in ("Left", "Right"):
        for joint, radius in [
            ("Arm", 0.54),
            ("UpLeg", 0.42),
            ("Leg", 0.39),
            ("ForeArm", 0.41),
        ]:
            a, b = bones[side + joint]
            eligible |= np.linalg.norm(v - a, axis=1) < np.linalg.norm(a - b) * radius
    collapsed = (low < 0.49) | (high > 1.82)
    if adaptive:
        # A regular cage can pinch to a very thin surface once its control
        # points are averaged or its first displacement layers are attached.
        limit = limit_operator(q, len(rest))
        active = eligible[t].any(1)
        J, _ = jacobian(limit @ rest, t[active])
        k, b, *_ = stretches(J @ (limit @ v))
        collapsed[active] |= (k < 0.515) | (b > 1.82)
    skin = np.unique(t[eligible[t].any(1) & collapsed])
    if not len(skin):
        return np.zeros(len(v))
    lengths = np.array(
        [
            np.linalg.norm(np.diff(bones[side + "Arm"], axis=0))
            for side in ("Left", "Right")
        ]
    )
    dist = cKDTree(v[skin]).query(v)[0]
    return ramp(0.34, 0.09, dist / np.mean(lengths))


def stabilize(v, rest, q, free, floor=0.55, pin=0.14, bend=0.24, levels=1, steps=80):
    """Optimize in cage coordinates. Keep the low-frequency displacement coherent."""
    active = free > 1.0e-5
    if not np.any(active):
        return v.copy(), dict(changed=0)
    a, b, D = adjacency(q, len(v))
    mass = surface_spacing(D, rest)
    h = np.median(mass[active])
    d = D[:, active]
    L = (D.T @ D)[:, active]
    reg = pin * (d.T @ d) + bend * (L.T @ L) / 4.0
    reg += sparse.diags((0.062 * mass[active] / h + 0.04) / (free[active] ** 2 + 0.005))
    P = sparse.eye(len(rest), format="csr")
    blocks = []
    weight = []
    statistics = []
    for j in range(levels + 1):
        for s in [P, limit_operator(q, P.shape[0]) @ P]:
            mobile = s @ free
            t = all_halves(q)
            t = t[(mobile[t].max(1) > 0.065)]
            if not len(t):
                continue
            J, area = jacobian(s @ rest, t)
            J = J @ s
            ratio = stretches(J @ v)[0]
            use = ratio < max(0.89, floor + 0.20)
            statistics.append(
                dict(
                    low=float(ratio.min()),
                    short=int((ratio < 0.35).sum()),
                    count=len(t),
                )
            )
            blocks.append(J[use.repeat(2)])
            weight.append(area[use] / h * (2.5**j) * 0.5)
        if j < levels:
            op, q = catmull(P.shape[0], q)
            P = op @ P
    if not any(len(w) for w in weight):
        return v.copy(), dict(changed=0, initial=statistics)
    m = sparse.vstack(blocks, format="csr")
    ref = m @ v
    target = unit(np.cross(ref[::2], ref[1::2]))
    local = m[:, active]
    w = np.concatenate(weight)
    # Coordinates are metres on disk. A scale near the edge length improves conditioning.
    distance = np.sqrt(h)

    def energy(x):
        y = x.reshape(-1, 3)
        motion = local @ y * distance
        loss, grad = penalty(ref + motion, w, target, floor)
        g = reg @ y
        return loss + 0.5 * np.sum(y * g), (distance * (local.T @ grad) + g).ravel()

    res = minimize(
        energy,
        np.zeros((int(active.sum()) * 3)),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=steps, ftol=1.0e-11, gtol=1.0e-8, maxcor=14),
    )
    out = v.copy()
    out[active] += res.x.reshape(-1, 3) * distance
    low, high, *_ = stretches(m @ out)
    area = dot(np.cross((m @ out)[::2], (m @ out)[1::2]), target)
    report = dict(
        changed=int(active.sum()),
        steps=int(res.nit),
        loss=float(res.fun),
        minimum=float(low.min()),
        maximum=float(high.max()),
        area=float(area.min()),
        initial=statistics,
        median_mm=float(
            np.median(np.linalg.norm(out[active] - v[active], axis=1)) * 1000
        ),
        max_mm=float(np.max(np.linalg.norm(out - v, axis=1)) * 1000),
    )
    return out, report
