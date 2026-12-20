"""Integrate measured tangent changes instead of fading a height patch.

On each mesh edge we predict the new normal component of the edge vector.
A joint solve spreads the resulting motion over the connected surface.
There is never a separate offset for two sides of an observation boundary.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from base import unit, ramp
from depth.shell.normal_fit import scalar
from depth.shell.surface import average
from smooth_evidence import area


def project(
    v,
    t,
    span,
    fields,
    *,
    reach=0.32,
    quiet=0.1,
    soft=0.015,
    limit=0.26,
    gain=1.0,
    sweeps=840,
    threshold=2.0e-5,
    pinned=None,
    width=None,
    tension=1.0,
):
    if min(span, limit, quiet, reach, threshold, sweeps) <= 0 or min(soft, gain) < 0:
        raise ValueError("Invalid continuity solve")
    axis = fields["axis"]
    target = fields["predicted"]
    gate = fields["weight"]
    if not gate.any():
        return np.zeros_like(v), dict(affected=0)
    x = np.float32((v - v.mean(0)) / span)
    mass = area(x, t)
    g = average(t, len(v))
    # Solve through a collar beyond the last nonzero gradient. The collar
    # is screened continuously, so its exterior has little residual shift.
    edge = np.median(np.linalg.norm(x[t[:, 1]] - x[t[:, 0]], axis=1))
    steps = int(np.ceil(3.0 * quiet / edge))
    selected = np.float32(gate > 0.0)
    for _ in range(steps):
        selected = np.float32(selected + g @ selected > 0)
    if pinned is not None:
        selected[np.asarray(pinned, dtype=bool)] = 0.0
    if not selected.any():
        return np.zeros_like(v), dict(affected=0)
    i, j = sparse.triu(g.maximum(g.T), k=1).nonzero()
    use = selected[i] + selected[j] > 0
    i, j = i[use], j[use]
    length = scalar(x[i] - x[j], x[i] - x[j])
    # Positive weights for obtuse and skinny triangles. A uniform
    # triangular patch has conductance 1/sqrt(3) per edge.
    w = np.float32((mass[i] + mass[j]) / np.maximum(3.0 * length, edge**2 * 0.45))
    strength = 0.5 * (gate[i] + gate[j])
    normal = unit(target[i] + target[j])
    u = scalar(axis[i], normal)
    r = scalar(axis[j], normal)
    confidence = ramp(0.23, 0.68, np.minimum(u, r)) * strength
    u = 1.0 - confidence * (1.0 - u)
    r = 1.0 - confidence * (1.0 - r)
    # Minimise |r*h_j - u*h_i + normal.(x_j-x_i)|^2. The
    # unfitted edge retains its existing relative displacement.
    change = scalar(x[j] - x[i], normal) * confidence
    length_scale = quiet + (reach - quiet) * gate
    penalty = mass / np.square(length_scale)
    if width is not None:
        penalty += np.sqrt(mass) * tension * np.asarray(width)
    bins = lambda k, a: np.bincount(k, weights=a, minlength=len(x))
    diagonal = bins(i, w * (u * u + soft)) + bins(j, w * (r * r + soft)) + penalty
    b = bins(i, w * change * u) - bins(j, w * change * r)
    active = np.flatnonzero(selected)
    row = np.cumsum(selected.astype("i")) - 1
    inside = (selected[i] * selected[j]) > 0.0
    block = sparse.csr_matrix(
        (-(w * (r * u + soft))[inside], (row[i[inside]], row[j[inside]])),
        shape=(len(active),) * 2,
    )
    d = np.float64(diagonal[active])
    matrix = block + block.T + sparse.diags(d, format="csr")
    rhs = np.float64(b[active])
    ans, code = cg(
        matrix,
        rhs,
        rtol=threshold,
        atol=1.0e-11,
        maxiter=sweeps,
        M=sparse.diags(1.0 / d, format="csr"),
    )
    error = float(
        np.linalg.norm(matrix @ ans - rhs) / max(1.0e-10, np.linalg.norm(rhs))
    )
    if code or not np.isfinite(error) or error > 2.0 * threshold and np.linalg.norm(rhs) > 1e-6:
        raise ValueError(f"Tangent integration did not converge (CG {code}, residual {error:.3g})")
    out = np.zeros_like(x)
    out[active] = axis[active] * (gain * span * limit * np.tanh(ans[:, None] / limit))
    return out, dict(
        affected=int(len(active)),
        limitHits=int((abs(ans) > limit).sum()),
        relative=error,
        status=int(code),
        maxMm=float(np.linalg.norm(out, axis=1).max()),
    )
