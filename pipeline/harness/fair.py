"""Remove acquisition ridges without cutting the welded surface.

Quadratic fairing of the normal component, in metres. Only the provided mask
and a geodesic skirt can move. Both diagonals contribute to the metric.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from base import triangles, normals, unit
from harness.surface import adjacency, dot, linear, visible, ratio
from harness.elastic import all_halves, jacobian
from raster import sample


def projected(v, q, sensors, field="coverage"):
    mask = np.zeros(len(v))
    n = normals(v, q)
    f = triangles(q)
    for s in sensors:
        _, uv, _, w = visible(s.view, s.cam, v, n, f)
        mask = np.maximum(mask, w * sample(s.fields[field].astype("f"), uv))
    return mask


def intrinsic(v, q, seed, extent):
    if not seed.any():
        return np.full(len(v), np.inf)
    a, b, d = adjacency(q, len(v))
    arc = np.linalg.norm(d @ v, axis=1)
    g = sparse.csr_matrix((arc, (a, b)), shape=(len(v), len(v)))
    return dijkstra(
        g, directed=False, indices=np.flatnonzero(seed), limit=extent, min_only=True
    )


def patch(q, weight, rings=3):
    """Add closed rings to keep the numerical boundary outside the active set."""
    active = weight > 0
    for _ in range(rings):
        active[q[active[q].any(axis=1)]] = True
    lookup = np.full(len(active), -1)
    idx = np.flatnonzero(active)
    lookup[idx] = np.arange(len(idx))
    t = active[q].all(axis=1)
    return idx, lookup[q[t]]


def metric(v, q):
    f = all_halves(q)
    J, area = jacobian(v, f)
    # Half of each triangulation contributes. The lumped mass sums to the
    # average of the two surface areas.
    L = J.T @ sparse.diags(np.repeat(0.5 * area, 2)) @ J
    mass = np.bincount(f.ravel(), np.repeat(area / 6, 3), minlength=len(v))
    if np.any(mass <= 0):
        raise ValueError("Check isolated vertices")
    return L.tocsr(), mass


def curvature(v, q):
    L, mass = metric(v, q)
    return dot(L @ v, normals(v, q)) / mass


def fair(v, q, weight, radius=0.010, retain=0.0, quality=1.0, max_mm=4.0):
    """Estimate a small height correction, constrained to remain in its region.

    To first order, adding displacement d along the normal changes integrated
    mean curvature by L d. Preserve coarse curvature and suppress small steps.
    Constant-curvature neighbourhoods have no preferred displacement when the
    full low-frequency component is retained. The rest of the skin is fixed.
    """
    if radius <= 0 or max_mm <= 0 or not 0 <= retain <= 1 or not 0 <= quality <= 1:
        raise ValueError("Check filter parameters")
    active = weight > 1.0e-4
    if not active.any():
        return v.copy()
    L, mass = metric(v, q)
    n = normals(v, q)
    # Move a narrow peak along the normal of its support. Pointwise normals
    # converge inside small radii of curvature even on a convex, regular chart.
    align = mass / (0.8 * radius) ** 2
    n = unit(linear(L + sparse.diags(align), align[:, None] * n))
    k = dot(L @ v, n)
    g = mass / (2.8 * radius) ** 2
    if retain:
        coarse = linear(L + sparse.diags(g), k / (2.8 * radius) ** 2)
        k = k - retain * mass * coarse
    W = sparse.diags(np.clip(weight, 0.0, 1.0) / mass)
    # Keep one full stencil on the outside of the transition. Hard assignment
    # of covered pixels would promote the boundary itself to a material crease.
    k2 = L.T @ W
    mass_pin = mass / (radius**4 * np.maximum(0.002, weight))
    B = (k2 @ L + sparse.diags(mass_pin)).tocsr()
    d = np.zeros(len(v))
    d[active] = linear(B[active, :][:, active], -(k2 @ k)[active])
    d = quality * max_mm * 0.001 * np.tanh(d / (max_mm * 0.001))
    y = v + n * d[:, None]
    r = ratio(v, y, all_halves(q))
    if r.min() < 0.42:
        j = all_halves(q)[r.argmin()]
        raise ValueError(
            (
                "Check for collapsed patches",
                r.min(),
                v[j],
                d[j],
                weight[j],
                k[j] / mass[j],
            )
        )
    return y
