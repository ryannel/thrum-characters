"""Camera-only experiment using a common axis for a turntable sequence.

In the coordinate system of the first image, Q_i = R_i R_0^T must leave
one common unit axis invariant. No azimuth is imposed. Exclude high/low
cameras using their original optical direction, before the fit. A vertical
axis is a separate, stronger hypothesis and can be evaluated independently.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def level_indices(rotations):
    r = np.asarray(rotations, dtype=float)
    if r.ndim != 3 or r.shape[1:] != (3, 3) or len(r) < 3 or not np.isfinite(r).all():
        raise ValueError("Expected finite camera rotations")
    return np.flatnonzero(abs(r[:, 2] @ r[0, 1]) < 0.5)


def error(rotations, indices, *, vertical=False, weights=None):
    """Minimum squared angular chord residual after eliminating the axis."""
    if len(indices) < 3 or 0 not in indices:
        raise ValueError("Need the front and at least two other level exposures")
    q = rotations[indices] @ rotations[0].T
    block = (q - np.eye(3)).reshape(-1, 3)
    if vertical:
        axis = np.array([0.0, 1.0, 0.0])
    else:
        rows = block if weights is None else weights[:, None] * block
        vals, vectors = np.linalg.eigh(rows.T @ rows)
        if vals[1] <= 1e-10:
            raise ValueError("Rotation axis cannot be identified")
        axis = vectors[:, 0]
        if axis[1] < 0:
            axis = -axis
    return block @ axis, axis


def linearize(bases, parameters, counts, *, vertical=False, sigma=0.035, eps=1.0e-6):
    """Normal equations for fixed and re-estimated axes in the pose solve."""
    par = np.asarray(parameters, dtype=float)
    counts = np.asarray(counts, dtype=float)
    indices = level_indices(bases)
    if (
        par.shape != (len(bases), 7)
        or counts.shape != (len(bases),)
        or not np.isfinite(par).all()
        or not np.isfinite(counts).all()
        or np.any(counts <= 0.0)
        or not np.isfinite([sigma, eps]).all()
        or min(sigma, eps) <= 0.0
        or np.any(par[0])
    ):
        raise ValueError("Expected fixed front, finite cameras and positive weights")
    factors = np.repeat(np.sqrt(counts[indices]) / sigma, 3)

    def project(p):
        r = Rotation.from_rotvec(p[:, :3]).as_matrix() @ bases
        delta, axis = error(r, indices, vertical=vertical, weights=factors)
        return factors * delta, axis

    residual, direction = project(par)
    J = np.zeros((len(residual), par.size))
    for k in indices:
        if not k:
            continue
        for j in range(3):
            values = par.copy()
            values[k, j] += eps
            J[:, k * par.shape[1] + j] = (project(values)[0] - residual) / eps
    return J.T @ J, J.T @ residual, float(residual @ residual), direction
