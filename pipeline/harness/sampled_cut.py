"""Motion-only contact constraints lifted to a subdivided cage.

Use a clear sample to orient each separating axis. At a supplied instant
only the control-point field is variable. A fixed bone or a previous pose
correction can contribute an arbitrary known displacement.
"""

import numpy as np
from scipy import sparse
from harness.lid_motion import Planes
from harness.sliding_contact import DrivenBounds
from harness.separation import axes


def sampled_cut(reference, driven, tri, pairs, operator, factors, *, margin=0.10):
    if (
        reference.shape != driven.shape
        or reference.ndim != 2
        or reference.shape[1] != 3
        or not sparse.issparse(operator)
        or operator.shape[0] > len(reference)
        or operator.shape[1] == 0
        or tri.ndim != 2
        or tri.shape[1] != 3
        or tri.dtype.kind not in "ui"
        or pairs.ndim != 2
        or pairs.shape[1] != 2
        or not len(pairs)
        or pairs.dtype.kind not in "ui"
        or pairs.min() < 0
        or pairs.max() >= len(tri)
        or not 0.0 < margin < 2.0
    ):
        raise ValueError("Check geometry and corrective inputs")
    coeff = np.asarray(factors, float)
    if (
        coeff.ndim != 1
        or not np.isfinite(coeff).all()
        or not np.any(abs(coeff) > 1.0e-7)
    ):
        raise ValueError("Inactive motion field")
    left, right = tri[pairs].transpose(1, 0, 2)
    if min(left.min(), right.min()) < 0 or max(left.max(), right.max()) >= len(driven):
        raise ValueError("Check triangle")
    n, gap = axes(reference[left], reference[right])
    if not np.all(gap > 1.0e-7):
        raise ValueError("Need a clear side witness")
    a = np.repeat(left, 3, axis=1).ravel()
    b = np.tile(right, (1, 3)).ravel()
    dirs = np.repeat(n, 9, axis=0)

    # Rows outside the subdivision table are passive. Their exact positions
    # still enter the offset and may be in motion between instants.
    def stencil(ids):
        selected = ids < operator.shape[0]
        return operator[np.where(selected, ids, 0)].multiply(selected[:, None]).tocsr()

    basis = stencil(a) - stencil(b)
    op = Planes(operator.shape[1]).matrix(basis, dirs)
    delta = np.einsum("ni,ni->n", driven[a] - driven[b], dirs)
    floor = np.repeat(np.minimum(margin, gap * 0.75), 9) - delta
    return DrivenBounds(sparse.hstack([c * op for c in coeff], format="csr"), floor)


def clear_neighbors(states, excluded):
    """Closest clear control vector. Preserve the observed pose order on ties."""
    if len(dict(states)) != len(states) or set(excluded) - dict(states).keys():
        raise ValueError("Check samples")
    keys = sorted(set().union(*(row.keys() for _, row in states)))
    u = np.array([[row.get(k, 0.0) for k in keys] for _, row in states], float)
    clean = np.array(
        [i for i, (name, _) in enumerate(states) if name not in excluded], int
    )
    if not len(clean) or not np.isfinite(u).all():
        raise ValueError("No useful clear neighbors")
    out = {}
    for i, (name, _) in enumerate(states):
        if name in excluded:
            j = np.argmin(np.sum((u[clean] - u[i]) ** 2, axis=1))
            out[i] = int(clean[j])
    return out


def buccal_witness(p, tri, arch, pairs, step=0.70):
    """Orient cuts where a lip was already inside an anterior crown or gum.

    A time neighbor can be separated along the direction of sliding. It
    would prevent the lip from sliding past the next tooth. Use a short
    outward probe perpendicular to the row to choose a side, then compute
    each separating plane on these triangles. The probe never becomes part
    of the mesh. Reject a crossing without a clear, unambiguous witness.
    """
    skin = arch.part[pairs] == 0
    side = arch.side[pairs]
    if (
        not 0.1 <= step <= 2.0
        or not np.all(skin.sum(1) == 1)
        or not np.all(np.abs(side).sum(1) == 1)
    ):
        raise ValueError("Check skin and dental contact")
    out = p.copy()
    changed = set()
    for which in (-1, 1):
        region = (side == which).any(1)
        if not region.any():
            continue
        row = np.unique(tri[(arch.side == which) & (arch.part == 4)])
        arc = p[row]
        center = np.median(arc, axis=0)
        center[2] = np.quantile(arc[:, 2], 0.84) - np.ptp(arc[:, 0]) * 0.52
        idx = np.unique(tri[pairs[region][skin[region]]])
        v = p[idx] - center
        if changed.intersection(idx) or np.any(v[:, 2] <= 0.0):
            raise ValueError("Ambiguous contact or behind arch")
        changed.update(idx)
        v[:, 1] = 0.0
        out[idx] += step * v / np.linalg.norm(v, axis=1, keepdims=True)
    return out
