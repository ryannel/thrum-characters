"""Integrate measured motion and measured turns on the actual mesh.

Displacements are 3-D vectors. Moving a whole overhang is inexpensive,
even when the two sides face away from one another. Bending a supported
edge away from its measured slope is costly. No image or mask is resampled
as a consequence of this solve.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, LinearOperator
from base import unit
from depth.shell.deform import metrics
from depth.shell.normal_fit import scalar
from surface_flow import heat, walk
import coherence
import envelope


def matrices(planes):
    """Expand the point equations from all cameras to symmetric blocks."""
    Q = np.zeros((len(planes), 3, 3), "f")
    j = np.arange(3)
    Q[:, j, j] = planes[:, :3]
    Q[:, j, (j + 1) % 3] = Q[:, (j + 1) % 3, j] = planes[:, 3:6]
    return Q, planes[:, 6:]


def assemble(x, t, source, target, certainty, data, *, reach, stretch, rotation):
    """One block row per vertex, with equal and opposite edge loads.

    For a directed edge e the first-order rotation constraint is
    n dot (du_i-du_j) = -(target-n) dot e. Using the normal half way
    between the directions gives the finite-rotation secant. A weak
    isotropic term also transports the unobserved tangent components.
    """
    if reach <= 0 or stretch <= 0 or not 0 <= rotation <= 1 or np.any(certainty < 0):
        raise ValueError("Invalid material scales")
    mass, lap = metrics(x, t)
    matrix, b = matrices(data)
    local = np.float32(mass / reach**2)
    matrix *= local[:, None, None]
    rhs = np.float32(b * local[:, None])
    v = unit(source + target)
    delta = target - source
    omega = np.cross(source, target)
    edges = sparse.triu(lap, k=1, format="coo")
    h = lap.tocsr()
    h.sort_indices()
    hdata = np.zeros((len(h.data), 3, 3), "f")
    # The off-diagonal blocks of the Laplacian repeat each link.
    indices = np.repeat(np.arange(len(x), dtype="i"), np.diff(h.indptr))
    eye = np.eye(3, dtype="f")
    diagonal = indices == h.indices
    sparse_indices = np.flatnonzero(~diagonal)
    if int(diagonal.sum()) != len(x) or len(sparse_indices) != 2 * edges.nnz:
        raise ValueError("Isolated vertex or missing edge")
    # Keep peak allocations bounded on the high-resolution sculpt.
    for start in range(0, len(sparse_indices), 90000):
        ids = sparse_indices[start : start + 90000]
        i, j = indices[ids], h.indices[ids]
        edge = x[i] - x[j]
        weight = np.float32(-h.data[ids])
        R = np.zeros((len(i), 3, 3), "f")
        load = np.zeros((len(i), 3), "f")
        for k in (i, j):
            a = v[k]
            level = 0.5 * certainty[k]
            R += a[:, :, None] * a[:, None, :] * level[:, None, None]
            diff = -scalar(edge, delta[k]) * level
            load += a * diff[:, None]
            if rotation:
                load += np.cross(omega[k], edge) * (stretch * rotation * level[:, None])
        hdata[ids] = -(R + stretch * eye) * weight[:, None, None]
        np.add.at(matrix, i, -hdata[ids])
        np.add.at(rhs, i, load * weight[:, None])
    hdata[diagonal] = matrix
    dim = len(x) * 3
    K = sparse.bsr_matrix((hdata, h.indices, h.indptr), shape=(dim, dim))
    return K, rhs, matrix


def integrate(
    v,
    t,
    source,
    target,
    w,
    data,
    span,
    *,
    reach=0.11,
    stretch=0.148,
    rotation=0.74,
    sweeps=140,
    precision=0.0008,
    limit=0.072,
    ease=0.0,
    gain=1.0,
):
    if min(span, limit, precision, sweeps) <= 0 or min(gain, ease) < 0:
        raise ValueError("Invalid movement scale")
    if np.any(np.sum(data[:, :3], axis=1) <= 0):
        raise ValueError("Missing position prior")
    x = np.float32(v / span)
    rows = np.float32(data).copy()
    rows[:, 6:] /= span
    K, rhs, diag = assemble(
        x,
        t,
        np.float32(source),
        np.float32(target),
        np.float32(w),
        rows,
        reach=reach,
        stretch=stretch,
        rotation=rotation,
    )
    inverse = np.linalg.inv(diag)

    def mv(a):
        return np.einsum("ijk,ik->ij", inverse, a.reshape(-1, 3)).ravel()

    condition = LinearOperator(K.shape, dtype="f", matvec=mv)
    b = rhs.ravel()
    sol, code = cg(K, b, M=condition, maxiter=sweeps, rtol=precision)
    if code < 0 or not np.isfinite(sol).all():
        raise ValueError("Invalid surface solution")
    error = float(np.linalg.norm(K @ sol - b) / max(1.0e-12, np.linalg.norm(b)))
    motion = sol.reshape((-1, 3))
    length = np.linalg.norm(motion, axis=1)
    motion = motion * (gain * span / np.hypot(1.0, length / limit))[:, None]
    if ease:
        motion = heat(walk(x, t), motion, ease)
    return motion, dict(
        relative=error, maximum=float(length.max() * span), converged=bool(code == 0)
    )


def refine(v, t, images, span, *, positions=None, turns=None, **params):
    rows, counts = envelope.refine(
        v, t, images, span, equations=True, **(positions or {})
    )
    current, desired, w, details = coherence.refine(
        v, t, images, span, equations=True, **(turns or {})
    )
    delta, report = integrate(v, t, current, desired, w, rows, span, **params)
    return delta, dict(contours=counts, samples=details, **report)
