"""Smooth MHR's high-frequency response around its newly separated wet margins."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from mhr_fit import smooth
from mhr_mesh import angle, path_distance
from registration import relax


class Chin:
    """Round the submental fold as the native jaw falloff compresses it.

    Follow the existing deformed surface with a local screened Laplacian.
    Keep the surrounding tissue fixed and spread the compressed patch in
    depth to limit volume loss. The offsets are in mm and shared by both LODs.
    """

    def __init__(self, base, triangles, menton):
        x, y, z = (base - menton).T
        radius = np.sqrt((x / 36) ** 2 + ((y + 1) / 34) ** 2 + (z / 21) ** 2)
        i = self.indices = np.flatnonzero(radius < 1.6)
        mass, lap = relax(base, triangles)
        self.lap = lap[i]
        system = self.lap[:, i].tocsc() + sparse.diags(mass[i] / 5.8**2, format="csc")
        self.solve = splu(system).solve
        depth = y[i]
        self.support = np.column_stack(
            (np.zeros(len(i)), 1.8 * np.tanh((depth + 5) / 10) - 0.65, -0.9 * smooth((depth + 8) / 16))
        )
        # Taper before the neck-side fold so compression stays local.
        self.mask = ((1 - smooth((radius[i] - 0.5) / 0.52)) * (1 - smooth((depth + 8) / 19)))[:, None]

    def apply(self, p, opening):
        if opening > 0.4:
            fair = self.solve(-(self.lap @ p))
            p[self.indices] += smooth((opening - 0.4) / 0.6) * self.mask * (fair + self.support)


class Spread:
    """Screened edge Laplacian. Displacements flow over the cut tissue only."""

    def __init__(self, p, t, region, radius, seeds=()):
        ids = self.ids = np.flatnonzero(region)
        f = t[region[t].any(1)]
        edges = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
        i, j = edges.T
        d = np.linalg.norm(p[i] - p[j], axis=1)
        w = 1.0 / np.maximum(d, 0.075)
        A = sparse.csr_matrix((w, (i, j)), shape=(len(p), len(p)))
        A += A.T
        graph = sparse.csgraph.laplacian(A).tocsr()
        g = graph[ids][:, ids].tocsc()
        lengths = np.bincount(edges.ravel(), weights=np.repeat(d, 2), minlength=len(p))
        penalty = np.maximum(lengths[ids] / (4 * radius**2), 0.001)
        penalty[np.searchsorted(ids, seeds)] = 1e5
        self.solve = splu(g + sparse.diags(penalty, format="csc")).solve
        self.penalty = penalty[:, None]

    def apply(self, field):
        out = field.copy()
        out[self.ids] = self.solve(self.penalty * field[self.ids])
        return out


def balance_lids(p, t, rings, eyes):
    """Even out the sampling of each rim over the first few mm at the canthi.

    At the outer corner the first lid edges measure .58 and 3.2 mm. Their
    ratio otherwise requires excessive extension of the shorter edge on
    every blink. Follow the source curves with a small tangential slide.
    """
    for key, ring in rings.items():
        delta = np.zeros_like(p)
        for path in arcs(ring, p):
            curve = p[path]
            length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
            uniform = np.linspace(0, length[-1], len(length))
            influence = 0.54 * smooth((8.0 - np.minimum(length, length[-1] - length)) / 6.0)
            sample = length + influence * (uniform - length)
            delta[path] = np.stack([np.interp(sample, length, c) for c in curve.T], axis=1) - curve
        mask = np.linalg.norm(p - eyes[key], axis=1) < 24
        p += Spread(p, t, mask, 2.0, ring).apply(delta)
    return p


def seated(p, t, lip, w, wet):
    """Align the opposed wet rims under the seal and relax the two corners."""
    mask = np.linalg.norm(p - wet, axis=1) < 32
    a = angle(lip, p)
    x = p[lip, 0] - wet[0]
    # The source curtains actually reverse the upper and lower boundaries.
    # Preserve the material smile bow, and unroll the folded commissures.
    gap = np.sin(a)
    line = 0.32 * np.exp(-(((abs(x) - 9.0) / 6.0) ** 2)) - 1.12 * (x / 21) ** 4
    correction = np.zeros_like(p)
    correction[lip, 2] = wet[2] + line + gap * 0.07 - p[lip, 2]
    correction[lip, 1] = 0.026 * x * x + wet[1] - p[lip, 1]
    correction[lip, 0] = 0.25 * np.cos(a)
    low = lip[np.sin(a) < 0]
    high = lip[np.sin(a) >= 0]
    a_dist = path_distance(p, t, high)
    b_dist = path_distance(p, t, low)
    pairs = matching(lip, p)
    correction = install(p + correction, pairs) - p
    corrected = p + Spread(p, t, mask, 5.0, lip).apply(correction)
    install(corrected, pairs)
    # Fair the collapsed return without erasing the outer vermilion roll.
    r = np.minimum(a_dist, b_dist)
    degree = np.bincount(t.ravel(), minlength=len(p))
    region = np.flatnonzero(mask & (r < 6.0) & (r > 0))
    weight = (0.42 * smooth((6 - r[region]) / 4.0) * smooth((abs(p[region, 0] - wet[0]) - 9.0) / 9))[
        :, None
    ]
    g = sparse.csr_matrix(
        (np.ones(t.size), (t.ravel(), np.roll(t, 1, axis=1).ravel())), shape=(len(p),) * 2
    )
    g = sparse.diags(1 / np.maximum(degree[region], 1.0)) @ g[region]
    for _ in range(10):
        corrected[region] += weight * (g @ corrected - corrected[region])
    # Keep the two fleshy returns on their respective sides of the seal.
    # A harmonic side label tends to zero around a shared corner.
    top, bottom = arcs(lip, corrected)
    sample = np.zeros_like(p)
    sample[top[1:-1], 2] = 1
    sample[bottom[1:-1], 2] = -1
    polarity = Spread(corrected, t, mask, 2.0, lip).apply(sample)[region, 2]
    # At the two shared endpoints fix the immediately adjacent fold to the
    # side indicated by its own boundary edge. The average label there is
    # ambiguous and can turn one triangle through the opposing wet return.
    endpoints = np.zeros(len(p), bool)
    endpoints[top[[0, -1]]] = True
    at_rim = r == 0
    corner = t[endpoints[t].any(1) & (at_rim[t].sum(1) == 2)]
    adjacent = corner[~at_rim[corner]]
    polarity[np.searchsorted(region, adjacent)] = 0.39 * sample[corner, 2].sum(1)
    z = np.interp(corrected[region, 0], corrected[top, 0], corrected[top, 2])
    cavity = 0.38 * polarity * np.minimum(1.0, r[region] / 0.7) * smooth((4.0 - r[region]) / 2.0)
    push = (z + cavity - corrected[region, 2]) * np.sign(polarity)
    dz = np.maximum(push, 0.0) * np.sign(polarity) * smooth(abs(polarity) / 0.45)
    corrected[region, 2] += dz
    return corrected, a_dist, b_dist, pairs


def blink_delta(p, t, ring, centre, native):
    """Native blink, reconciled to a shared wet line at the physical globe."""
    mask = np.linalg.norm(p - centre, axis=1) < 28
    x = (p[ring, 0] - centre[0]) * np.sign(centre[0])
    span = np.clip(1.0 - (x / 13.7) ** 2, 0, 1)
    final = p[ring].copy()
    final[:, 2] = centre[2] - 1.94 - 1.05 * span - 0.35 * x / 14
    final[:, 1] = centre[1] - 13.50 + 0.035 * x * x + 0.105 * x + 2.10 * smooth((x - 8.0) / 6.0)
    pairs = matching(ring, p)
    pos = p.copy()
    pos[ring] = final
    final = install(pos, pairs)[ring]
    d = native.copy()
    d[:, 0] *= 0.30
    d[:, 1] *= 0.56
    d[:, 2] *= 0.79
    correction = np.zeros_like(p)
    correction[ring] = final - p[ring] - d[ring]
    d += Spread(p, t, mask, 5.0, ring).apply(correction)
    sm = Spread(p, t, mask, 1.9, ring)
    d = sm.apply(d)
    return install(p + d, pairs) - p, pairs


def arcs(ring, p):
    """Both arcs, left to right with shared endpoints."""
    q = np.roll(ring, -np.argmin(p[ring, 0]))
    k = np.argmax(p[q, 0])
    return np.r_[q[0], q[: k - 1 : -1]], q[: k + 1]


def matching(ring, p):
    """Monotonic closest assignment between the unequal aperture margins.

    Preserve an exact 3-D piecewise linear closure at all knots. A finer arc
    may have multiple witnesses inside a coarser segment. Ties are monotonic.
    """
    high, low = arcs(ring, p)
    fine, coarse = sorted((high, low), key=len, reverse=True)
    fx, cx = p[fine, 0], p[coarse, 0]
    cost = (cx[:, None] - fx[None, :]) ** 2
    table = np.full_like(cost, np.inf)
    table[0, 0] = 0
    for i in range(1, len(coarse)):
        table[i, 1:] = cost[i, 1:] + np.minimum.accumulate(table[i - 1, :-1])
    indices = [len(fine) - 1]
    for i in range(len(coarse) - 2, -1, -1):
        indices.append(np.argmin(table[i, : indices[-1]]))
    indices = np.asarray(indices[::-1])
    u = np.interp(np.arange(len(fine)), indices, np.arange(len(coarse)))
    left = np.floor(u[1:-1]).astype(int)
    return np.stack((fine[1:-1], coarse[left], coarse[left + 1], 1.0 - u[1:-1] + left), axis=1)


def install(p, pairs):
    i, j, k = pairs[:, :3].astype(int).T
    w = pairs[:, 3, None]
    p[i] = w * p[j] + (1 - w) * p[k]
    return p
